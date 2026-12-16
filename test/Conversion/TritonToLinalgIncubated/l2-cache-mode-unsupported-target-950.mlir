// RUN: not triton-shared-opt --triton-to-linalg-incubated %s 2>&1 | FileCheck %s --check-prefix=ERROR
// REQUIRES: flir-incubated

// The 950 series is not admitted: the mode has not been measured there.
// ERROR: 'tt.load' op cache modifier .l2_disable is only supported on Ascend 910B and 910C; target is Ascend950DT_950x
// ERROR: 'tt.store' op cache modifier .l2_disable is only supported on Ascend 910B and 910C; target is Ascend950DT_950x
module attributes {hacc.target = #hacc.target<"Ascend950DT_950x">} {
  tt.func public @unsupported_target_950(%src: !tt.ptr<f16>, %dst: !tt.ptr<f16>) {
    %range = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %src_splat = tt.splat %src : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %src_ptr = tt.addptr %src_splat, %range : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    %value = tt.load %src_ptr cacheModifier = l2_disable : tensor<32x!tt.ptr<f16>>
    %dst_splat = tt.splat %dst : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %dst_ptr = tt.addptr %dst_splat, %range : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    tt.store %dst_ptr, %value cacheModifier = l2_disable : tensor<32x!tt.ptr<f16>>
    tt.return
  }
}
