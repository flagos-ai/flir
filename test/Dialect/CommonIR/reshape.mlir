// REQUIRES: flir-incubated
// RUN: triton-shared-opt %s | triton-shared-opt | FileCheck %s

// CHECK-LABEL: tt.func @reshape(
// CHECK-SAME: %[[SRC:.*]]: !tile.buf<[16], f32, shared>
// CHECK: %[[VIEW:.*]] = tile.reshape %[[SRC]] : <[16], f32, shared> -> <[2, 8], f32, shared>
// CHECK: %[[FLAT:.*]] = tile.reshape %[[VIEW]] : <[2, 8], f32, shared> -> <[16], f32, shared>
// CHECK: tt.return %[[FLAT]]
tt.func @reshape(%src: !tile.buf<[16], f32, shared>) -> !tile.buf<[16], f32, shared> {
  %view = tile.reshape %src : <[16], f32, shared> -> <[2, 8], f32, shared>
  %flat = tile.reshape %view : <[2, 8], f32, shared> -> <[16], f32, shared>
  tt.return %flat : !tile.buf<[16], f32, shared>
}

// CHECK-LABEL: tt.func @non_shared(
// CHECK: tile.reshape {{.*}} : <[2, 3], f16, ub> -> <[6], f16, ub>
tt.func @non_shared(%src: !tile.buf<[2, 3], f16, ub>) -> !tile.buf<[6], f16, ub> {
  %view = tile.reshape %src : <[2, 3], f16, ub> -> <[6], f16, ub>
  tt.return %view : !tile.buf<[6], f16, ub>
}
