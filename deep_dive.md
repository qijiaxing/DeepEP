# Code deep-dive

## Python API

```python
class HybridEPBuffer:
    def __init__():
        # Create C++ buffer - this will allocate all buffers during construction
        self.runtime = hybrid_ep_cpp.HybridEPBuffer()

    def dispatch(
        self,
        hidden: torch.Tensor,
        probs: torch.Tensor = None,
        routing_map: torch.Tensor = None,
    ):
        # 1. (optional) topk idx -> routing map
        routing_map, probs = indices_to_map(topk_idx, topk_weights, num_of_tokens, num_of_experts)

        # 2. Run metadata and gerenate handle 
        config = self.update_template_config()
        (...) = self.runtime.metadata_preprocessing() # (allgather and scan)
        handle = (...)

        # 3. Synchronize the stream to make sure data in the pinned_memory_buffer: num_dispatched_tokens_tensor is ready.
        torch.cuda.current_stream().synchronize()
        num_dispatched_tokens = num_dispatched_tokens_tensor.item()

        # 4. Do dispatch
        dispatched_token, dispatched_probs, dispatched_scaling_factor = (
            self.runtime.dispatch(
                config=config,
                hidden=hidden,
                # ...
            )
        )

```

## Allocate buffer

```cpp
void HybridEPBuffer::allocate_buffer() {
  // Token number at the worst case, all tokens are routed to the same expert.
  this->max_num_of_tokens = buffer_config.max_num_of_tokens_per_rank *
                                        buffer_config.num_of_ranks_per_node *
                                        buffer_config.num_of_nodes;
  allocate_buffer_for_preprocessing();
  allocate_buffer_for_dispatch();
  exchange_remote_handle();
}

void HybridEPBuffer::allocate_buffer_for_dispatch() {
  // Get max possible number of tokens
  auto expert_output_token_elts = max_num_of_tokens * buffer_config.hidden_dim;
  // Allocate buffer
  remote_allocator.allocate((void**)&dispatch_buffers.expert_output_token,
                            expert_output_token_elts * sizeof_token_data_type);

  // Get raw handle
  MemHandle handles[4];
  remote_allocator.get_handle(&handles[0], dispatch_buffers.expert_output_token);

  // Pack handles into tensor for exchange
  dispatch_memory_handles = torch::empty({static_cast<int64_t>(sizeof(handles))},
                                        torch::dtype(torch::kUInt8).device(torch::kCPU));
  memcpy(dispatch_memory_handles.data_ptr<uint8_t>(), handles, sizeof(handles));
}
```

## dispatch post process (copy data from buffer to torch tensor)

```cpp
Executor::dispatch_postprocess(HybridEpConfigInstance config,
                               DispatchBuffers& dispatch_buffers,
                               DispatchArgs& args) {
    // number of tokens
	int num_dispatched_tokens = 0;
	if (args.num_dispatched_tokens >= 0) {
	  num_dispatched_tokens = args.num_dispatched_tokens;
	} else {
	  num_dispatched_tokens = args.num_dispatched_tokens_tensor.value().item<int>();
	}   

    // allocate tensor
	size_t sizeof_token_data_type = get_token_data_type_size(dispatch_buffers.data_type);
	dispatched_tokens = torch::empty(
	    {num_dispatched_tokens, config.hidden_dim}, 
	    torch::dtype(args.hidden.dtype()).device(torch::kCUDA)
	);  
	auto res_sz = num_dispatched_tokens * config.hidden_dim * sizeof_token_data_type;

    // do copy
	CUDA_CHECK(cudaMemcpyAsync(dispatched_tokens.data_ptr(),
                               dispatch_buffers.expert_output_token,
                               res_sz,
                               cudaMemcpyDeviceToDevice,
                               args.stream));
}
```
