NB. ================================================================
NB. test_grad.ijs — gradients by J's D. (util/grad.ijs) on tinyllamas
NB. stories260K: the gradient of a text's loss by every tensor against
NB. central differences, and a step against it.
NB. ================================================================
coclass 'inference'
load './tests/j/test_harness.ijs'
load './inference.ijs'
load './models/llama.ijs'

init_counters ''

llm =: load_gguf_to_llm 'ggml-org/models/tinyllamas/stories260K.gguf'
names =: llm_weight_names llm
w =: llm_weights llm
tokens =: ; llm_tokenize (< llm) , < 'Once upon a time, there was a little girl named Lily.'
loss =: (llm ; tokens)&llm_loss

section_header 'Loss'
l0 =: loss w
assert_test ((0 = # $ l0) *. (0 < l0) *. l0 < 3) ; 'the model''s own story surprises it little: ' , ": l0
assert_test (l0 < (llm ; 1 , 7 + 13 * i. 15) llm_loss w) ; 'and less than tokens in no order'

section_header 'Gradient'
g =: loss D. 1 w
assert_test ((# g) = # w) ; 'a box per tensor: ' , ": # g
assert_test (($ each g) -: $ each w) ; 'each in the shape of its tensor'

NB. y = tensor, place in it, step: the weights with that one number moved
nudge =: 3 : 0
  'b i h' =. y
  t =. > b { w
  (< ($ t) $ (h + i { , t) i} , t) b} w
)
slope =: 3 : '((loss nudge y , 1e_4) - loss nudge y , _1e_4) % 2e_4'
NB. at the place of the largest gradient in tensor y
agrees =: 3 : 0
  gr =. , > y { g
  i =. (i. >./) | gr
  d =. slope y , i
  ok =. 1e_3 > | (d - i { gr) % d
  if. -. ok do. echo '  ' , (> y { names) , '   D. ' , (": i { gr) , '   differences ' , ": d end.
  ok
)
ok =: agrees"0 i. # w
assert_test (*./ ok) ; (": +/ ok) , ' of ' , (": # ok) , ' tensors agree with central differences to 3 digits'

section_header 'A step'
l1 =: loss w - each 0.01 * each g
assert_test (l1 < l0) ; 'a step of 0.01 against the gradient lowers the loss: ' , (": l0) , ' -> ' , ": l1

section_header 'The weights again'
w llm_set_weights llm
story =: 'Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red ball.'
assert_test (story -: llm complete 'Once upon a time' ; 40 ; < 0 0 0.95 0) ; 'with its weights back the model writes its story'

show_summary ''
