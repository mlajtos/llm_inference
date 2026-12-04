NB. ================================================================
NB. test_tinyllama.ijs — a llama file with a SentencePiece vocabulary
NB. and an output table of its own: tinyllamas stories260K (1.2 MB,
NB. 260 K weights, 512 tokens, no chat template).
NB. Token ids are llama.cpp's (llama-tokenize); the greedy text is the
NB. sample llama2.c gives for this model.
NB. ================================================================
coclass 'inference'
load './tests/j/test_harness.ijs'
load './inference.ijs'
load './models/llama.ijs'

init_counters ''

llm =: load_gguf_to_llm 'ggml-org/models/tinyllamas/stories260K.gguf'
greedy =: 0 0 0.95 0

toks =: 3 : '; llm_tokenize (< llm) , < y'

tok_check =: 4 : 0
  assert_test (x -: toks y) ; 'tokens of "' , (y rplc LF ; '\n') , '" are llama.cpp''s'
)

NB. the one token the model writes after the text
next_tok =: 3 : 0
  tk =. llm_tokenize (< llm) , < y
  out =. llm gen_loop_core (tk ; '' ; 1 ; 0 ; 0 ; 0.95 ; 0 ; < llm_stop_tokens llm)
  {: , > out
)

section_header 'Vocabulary'
assert_test ('llama' -: llm_arch llm) ; 'the architecture is llama'
assert_test (llm_is_spm llm) ; 'the vocabulary is SentencePiece'
assert_test ((, 2) -: , llm_stop_tokens llm) ; 'the stop token is </s>'

section_header 'Tokens'
1 403 407 261 378 tok_check 'Once upon a time'
1 346 306 414 432 263 304 341 443 tok_check 'Hello, world!'
1 410 259 424 414 410 262 427 412 331 419 tok_check ' two  spaces'
1 280 412 431 485 410 229 155 152 297 412 198 178 360 tok_check 'café ☕ naïve'
1 291 280 294 262 294 426 13 438 271 411 259 424 414 tok_check 'The cat sat.' , LF , 'Line two'
(, 1) tok_check ''

NB. a character the vocabulary lacks is written as its bytes, and read back
assert_test ('<s> café ☕ naïve' -: llm_detokenize (< llm) , < llm_tokenize (< llm) , < 'café ☕ naïve') ; 'byte tokens read back as their bytes'

section_header 'Text'
story =: 'Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red ball.'
assert_test (story -: llm complete 'Once upon a time' ; 40 ; < greedy) ; 'complete writes llama2.c''s story'

section_header 'Batch, chunks and a growing cache'
prompts =: 'Once upon a time, there was a little girl named Lily. She loved to play outside in the park.' ; 'Once upon a time' ; 'The dog'
alone =: 3 : 'llm complete y ; 30 ; < greedy'
texts =: alone each prompts
assert_test (texts -: llm complete_batch prompts ; 30 ; < greedy) ; 'a batch writes what each text writes alone'
NB. the prompt read 8 tokens at a time into a cache that starts at 8 positions
prefill_chunk_sz =: 8
KV_START =: 8
kv_meta =: ''
assert_test (texts -: alone each prompts) ; 'read in chunks of 8, cache from 8 positions: the same texts'
assert_test (8 < > 1 { kv_meta) ; 'the cache grew'
kv_meta =: ''
assert_test (texts -: llm complete_batch prompts ; 30 ; < greedy) ; 'and the same in a batch'
assert_test (8 < > 1 { kv_meta) ; 'the cache of the batch grew'
prefill_chunk_sz =: 256
KV_START =: 256
kv_meta =: ''

section_header 'Output table'
NB. With the rows of output.weight in reverse order the model must write
NB. token 511 - t where it wrote t: the scores come from output.weight,
NB. not from the embedding (in this file the two hold the same numbers).
out_table_check =: 3 : 0
  before =. next_tok 'Once upon a time'
  at =. llm_all_tensors llm
  at_idx =. 1 + 4 * ((4 * i. (# at) % 4) { at) i. < 'output.weight'
  assert_test (at_idx < # at) ; 'the file has an output.weight'
  w =. > at_idx { at
  if. emb_cols_g do. turned =. |."1 w else. turned =. |. w end.
  (< (< turned) at_idx} at) put__llm < 'all_tensors'
  after =. next_tok 'Once upon a time'
  (< at) put__llm < 'all_tensors'
  assert_test (after = 511 - before) ; 'scores come from output.weight'
)
out_table_check ''

section_header 'Unload'
unload_llm llm
assert_test (0 = # llm_all_tensors llm) ; 'the model holds no weights'
assert_test ((0 = # kv_meta) *. 0 = # k_cache_g) ; 'and so is the KV cache'

show_summary ''
