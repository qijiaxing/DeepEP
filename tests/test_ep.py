# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved
import argparse
import time
import torch
import torch.distributed as dist
import os
import deep_ep

from utils import bench, bench_kineto, init_dist, count_rdma_send_from_routing_map

HIDDEN_DIM = int(os.environ.get("HIDDEN_DIM", 7168))
MAX_NUM_OF_TOKENS_PER_RANK = int(os.environ.get("MAX_NUM_OF_TOKENS_PER_RANK", 4096))
# NUM_TOKENS_PER_RANK should equal or less than MAX_NUM_OF_TOKENS_PER_RANK
NUM_TOKENS_PER_RANK = int(os.environ.get("NUM_TOKENS_PER_RANK", 4096))
NUM_LOCAL_EXPERTS = int(os.environ.get("NUM_LOCAL_EXPERTS", 8))
TOPK = int(os.environ.get("TOPK", 8))
PAD_MULTIPLE = int(os.environ.get("PAD_MULTIPLE", 32))
ITERATIONS = int(os.environ.get("ITERATIONS", 100))
SEED = int(os.environ.get("SEED", 42))
USE_MNNVL = os.environ.get("USE_MNNVL", "0").strip().lower() in {"1", "true", "t", "yes", "y", "on"}
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# Will be set after the process group is initialized
NUM_OF_RANKS_PER_NODE = None
NUM_OF_NODES = None
NUM_OF_EXPERTS = None

def print_in_order(msg: str):
    """Print message in order by rank to avoid interleaved output"""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    for i in range(world_size):
        if i == rank:
            print(msg, flush=True)
        dist.barrier()

def init_tensor(
    hidden_dim: int,
    seq_len: int,
    topk: int,
    num_of_experts: int,
    use_fp8: bool = False,
):
    if use_fp8:
        hidden = torch.randint(
            low=0,
            high=256,
            size=(seq_len, hidden_dim),
            device="cuda",
            dtype=torch.uint8,
        )
    else:
        hidden = torch.randn(seq_len, hidden_dim, device="cuda", dtype=torch.bfloat16)
    probs = torch.zeros(seq_len, num_of_experts, device="cuda", dtype=torch.float32)
    topk_idx = torch.zeros(seq_len, topk, device="cuda", dtype=torch.int64)
    topk_weights = torch.zeros(seq_len, topk, device="cuda", dtype=torch.float32)
    scaling_factor = torch.randn(
        seq_len, hidden_dim // 128, device="cuda", dtype=torch.float32
    )

    routing_map = torch.zeros(seq_len, num_of_experts, device="cuda", dtype=torch.bool)

    for i in range(seq_len):
        # Force balanced routing for testing
        # selected_experts = torch.tensor([
        #     ((i * topk) % num_of_experts + val) % num_of_experts for val in range(topk)
        # ], device="cuda")
        selected_experts = torch.randperm(num_of_experts, device="cuda")[:topk]
        topk_idx[i, :] = selected_experts.to(torch.int64)
        topk_weights[i, :] = torch.randn(topk, device="cuda", dtype=torch.float32)
        routing_map[i, selected_experts] = True
        probs[i, selected_experts] = topk_weights[i, :]

    return hidden, probs, scaling_factor, routing_map, topk_idx, topk_weights



def run_mlp(buffer, hidden, probs, routing_map):
    # Dispatch
    (
        dispatched_hidden,
        dispatched_probs,
        dispatched_scaling_factor,
        handle,
    ) = buffer.dispatch(
        hidden=hidden,
        scaling_factor=None,
        probs=probs,
        routing_map=routing_map,
        num_of_experts=NUM_OF_EXPERTS,
    )

    _, _, _, num_dispatched_tokens, local_expert_routing_map, _, _ = handle
    num_dispatched_tokens = num_dispatched_tokens.cpu()
    local_expert_routing_map = local_expert_routing_map[
        : num_dispatched_tokens.item()
    ]
    # Simulate the permute and expert and unpermute. The expert is identity op
    copy_times = local_expert_routing_map.sum(dim=1)
    dispatched_hidden = dispatched_hidden.to(torch.bfloat16)
    hidden_to_combine = dispatched_hidden * copy_times.unsqueeze(1)
    probs_to_combine = dispatched_probs

    print_in_order(f'[rank {dist.get_rank()}] Routing map:\n{routing_map}')
    print_in_order(f'[rank {dist.get_rank()}] probs:\n{probs}')
    print_in_order(f'[rank {dist.get_rank()}] dispatched hidden: {dispatched_hidden.shape}')
    print_in_order(f'[rank {dist.get_rank()}] dispatched probs:\n{dispatched_probs}')

    # The check for the combine
    combined_hidden, combined_probs = buffer.combine(
        hidden_to_combine, probs_to_combine, handle
    )

    # The reconstucted value should be TOPK times larger than the input hidden
    combined_hidden = combined_hidden / TOPK

    return combined_hidden

def test_ep(group):

    hidden, probs, scaling_factor, routing_map, topk_idx, topk_weights  = init_tensor(
        hidden_dim=HIDDEN_DIM,
        seq_len=NUM_TOKENS_PER_RANK,
        topk=TOPK,
        num_of_experts=NUM_OF_EXPERTS,
        use_fp8=False,
    )
    # print_in_order(f'[rank {dist.get_rank()}] Routing map:\n{routing_map}\ntopk_idx:\n{topk_idx}')
    print_in_order(f'[rank {dist.get_rank()}] Routing map:\n{routing_map}')

    # Method 1: do MoE in batch
    print_in_order(f'[rank {dist.get_rank()}] Run MoE in batch')
    # Create buffer
    buffer_for_batch = deep_ep.HybridEPBuffer(
        group=group,
        hidden_dim=HIDDEN_DIM,
        max_num_of_tokens_per_rank=MAX_NUM_OF_TOKENS_PER_RANK,
        num_local_experts=NUM_LOCAL_EXPERTS,
        use_fp8=False,
        num_sms_preprocessing_api=32,
    )
    combined_hidden = run_mlp(buffer_for_batch, hidden, probs, routing_map)
    assert torch.allclose(combined_hidden, hidden, atol=2e-5, rtol=1e-2)
    print_in_order(f'[rank {dist.get_rank()}] Run MoE in batch, Pass!')

    # Method 2: do MoE by one expert each time
    # Step 1. Prepare single expert data
    # [tokens, num_experts] -> [tokens, ep_size, num_local_experts]
    #                       -> [num_local_experts, tokens, ep_size]
    print_in_order(f'[rank {dist.get_rank()}] Run MoE in single')
    routing_map_per_expert = routing_map.reshape(
        -1, group.size(), NUM_LOCAL_EXPERTS
    ).permute(2, 0, 1).contiguous()
    probs_per_expert = probs.reshape(
        -1, group.size(), NUM_LOCAL_EXPERTS
    ).permute(2, 0, 1).contiguous()
    # Step 2. Prepare final output
    output_tokens = torch.zeros_like(hidden)
    assert group.size() >= 4, "HybridEP requires num_local_experts * EP >= 4 when construct buffer!"
    buffer_for_single = deep_ep.HybridEPBuffer(
        group=group,
        hidden_dim=HIDDEN_DIM,
        max_num_of_tokens_per_rank=MAX_NUM_OF_TOKENS_PER_RANK,
        num_local_experts=1,
        use_fp8=False,
        num_sms_preprocessing_api=32,
    )
    for e_idx in range(NUM_LOCAL_EXPERTS):
        combined_hidden = run_mlp(buffer_for_single,
                                  hidden,
                                  probs_per_expert[e_idx],
                                  routing_map_per_expert[e_idx])
        output_tokens.add_(combined_hidden)

    # Step 3. Validate results
    assert torch.allclose(output_tokens, hidden, atol=2e-5, rtol=1e-2)
    print_in_order(f'[rank {dist.get_rank()}] Run MoE in single, Pass!')


def test_main(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    _, _, group = init_dist(local_rank, num_local_ranks)

    # JQ: set seed by rank
    seed = int(SEED + local_rank)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Set missing global vars
    global NUM_OF_RANKS_PER_NODE, NUM_OF_NODES, NUM_OF_EXPERTS
    if USE_MNNVL:
        NUM_OF_RANKS_PER_NODE = group.size()
        NUM_OF_NODES = 1
        NUM_OF_EXPERTS = NUM_LOCAL_EXPERTS * NUM_OF_RANKS_PER_NODE * NUM_OF_NODES
    else:
        NUM_OF_RANKS_PER_NODE = args.num_processes
        NUM_OF_NODES = group.size() // NUM_OF_RANKS_PER_NODE
        NUM_OF_EXPERTS = NUM_LOCAL_EXPERTS * NUM_OF_RANKS_PER_NODE * NUM_OF_NODES

    test_ep(group)

    # Exit
    dist.barrier()
    dist.destroy_process_group()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test intranode EP kernels')
    parser.add_argument('--num-processes', type=int, default=4,
                       help='Number of processes to spawn (default: 4)')
    parser.add_argument('--nsys-profile', action='store_true', default=False,
                       help='benchmark with nsys profile or not (default: False)')
    args = parser.parse_args()
    torch.multiprocessing.spawn(test_main, args=(args.num_processes, args), nprocs=args.num_processes)
