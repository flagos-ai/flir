// REQUIRES: flir-incubated
// RUN: triton-shared-opt %s --split-input-file --verify-diagnostics

tt.func @element_type(%src: !tile.buf<[4], f32, shared>) {
  // expected-error@+1 {{must preserve the element type}}
  %view = tile.reshape %src : <[4], f32, shared> -> <[2, 2], i32, shared>
  tt.return
}

// -----

tt.func @memory_space(%src: !tile.buf<[4], f32, shared>) {
  // expected-error@+1 {{must preserve the memory space}}
  %view = tile.reshape %src : <[4], f32, shared> -> <[2, 2], f32, global>
  tt.return
}

// -----

tt.func @count(%src: !tile.buf<[4], f32, shared>) {
  // expected-error@+1 {{must preserve the number of elements}}
  %view = tile.reshape %src : <[4], f32, shared> -> <[2, 3], f32, shared>
  tt.return
}

// -----

tt.func @zero(%src: !tile.buf<[0, 2], f32, shared>) {
  // expected-error@+1 {{source dimensions must be positive}}
  %view = tile.reshape %src : <[0, 2], f32, shared> -> <[0], f32, shared>
  tt.return
}

// -----

tt.func @negative(%src: !tile.buf<[4], f32, shared>) {
  // expected-error@+1 {{result dimensions must be positive}}
  %view = tile.reshape %src : <[4], f32, shared> -> <[-2, -2], f32, shared>
  tt.return
}

// -----

tt.func @source_overflow(%src: !tile.buf<[4611686018427387904, 2], f32, shared>) {
  // expected-error@+1 {{source element count overflows int64_t}}
  %view = tile.reshape %src : <[4611686018427387904, 2], f32, shared> -> <[1], f32, shared>
  tt.return
}

// -----

tt.func @result_overflow(%src: !tile.buf<[1], f32, shared>) {
  // expected-error@+1 {{result element count overflows int64_t}}
  %view = tile.reshape %src : <[1], f32, shared> -> <[2, 4611686018427387904], f32, shared>
  tt.return
}
