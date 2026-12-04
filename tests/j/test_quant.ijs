NB. ================================================================
NB. test_quant.ijs — tensor decoders against gguf-py (model-free).
NB. tests/j/quant_cases.ijs holds, per tensor type, the first blocks of a
NB. real tensor (512 elements) and gguf-py's decoding of them as f32
NB. (tests/python/quant_goldens.py). Each type is decoded whole and in
NB. chunks of 256 (decode_tensor_at), and must give gguf-py's numbers
NB. exactly; a type without a decoder must signal, not decode as zeros.
NB. ================================================================
coclass 'inference'
load './tests/j/test_harness.ijs'
load './gguf/gguf.ijs'
load './gguf/quant.ijs'
load './tests/j/quant_cases.ijs'

init_counters ''

unhex =: 3 : 'a. {~ 16 #. _2 ]\ ''0123456789abcdef'' i. y'

NB. as f32, like the reference; -: !.0 holds -0 equal to 0
as_f32 =: 3 : '_1 (3!:5) 1 (3!:5) , y'

quant_check =: 3 : 0
  'etype ne hex want' =. y
  raw =. unhex hex
  exp =. _1 (3!:5) unhex want
  nm =. elem_type_name etype
  for_chunk. 1048576 256 do.
    DECODE_CHUNK =: chunk
    got =. as_f32 decode_tensor_at (<etype) , (<ne) , (<0) , <raw
    assert_test (exp -:!.0 got) ; nm , ' equals gguf-py, ' , (": ne <. chunk) , ' at a time'
  end.
  NB. as a table of two rows, a row at a time
  DECODE_CHUNK =: 256
  got =. decode_tensor_at (<etype) , (< 2 , -: ne) , (<0) , <raw
  assert_test (((2 , -: ne) -: $ got) *. exp -:!.0 as_f32 got) ; nm , ' as a table, a row at a time'
  DECODE_CHUNK =: 1048576
)

section_header 'tensor decoders against gguf-py'
quant_check"1 QCASES
assert_test ((etype_known -. 15) -: /:~ > {."1 QCASES) ; 'a case for every type with a decoder but Q8_K'

section_header 'types without a decoder'
unsupported =: 3 : 0
  try.
    decode_tensor_at (<y) , (<256) , (<0) , < 1024 $ a.
    0
  catch.
    1
  end.
)
assert_test (unsupported 34) ; 'TQ1_0 signals an error'
assert_test (unsupported 35) ; 'TQ2_0 signals an error'
assert_test (unsupported 9) ; 'type 9 signals an error'

show_summary ''
