# The GPU tests a Turing (sm_75) build does not run: their kernels are not on Qwen4-35B-A3B's path there and need more
# shared memory than a Turing block may opt into (64 KB). docs/turing.md lists them with the reason.
#   gqa_attn_parity, gqa_far_parity, dense_kv_k8v5_parity: the dense models' prompt attention (80-100 KB a block)
#   exl3_gpu_parity: the EXL3 packs' dequantizer
if(BASALT_CUDA_CC STREQUAL "75")
  foreach(_t gqa_attn_parity gqa_far_parity dense_kv_k8v5_parity exl3_gpu_parity)
    if(TEST ${_t})
      set_tests_properties(${_t} PROPERTIES DISABLED TRUE)
    endif()
  endforeach()
endif()
