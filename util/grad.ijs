NB. Gradients by J's D.: the loss of a text by the weights of the model.
NB.
NB.   w =. llm_weights llm              the tensors, a list of boxes in the order of the file
NB.   llm_weight_names llm              their names
NB.   w llm_set_weights llm             puts them into the model
NB.   (llm ; tokens) llm_loss w         how surprised the model is by each next token, on average
NB.   (llm ; tokens) llm_loss D. 1 w    the gradient: a box per tensor, in its shape
NB.
NB. The loss runs the same batched forward as generation (the *_run_blocks_b verbs).

coclass 'inference'

llm_weight_names =: 3 : '(4 * i. 4 %~ # at) { at =. llm_all_tensors y'
llm_weights =: 3 : '(1 + 4 * i. 4 %~ # at) { at =. llm_all_tensors y'

NB. per architecture: the builder of block data, the batched forward, the scale of the embedding
llm_grad_arch =: 3 : 0
  mi =. llm_mi y
  select. llm_arch y
  case. 'llama' do. llama_pre_build_block_data`llama_run_blocks_b ; 1
  case. 'qwen2' do. qw2_pre_build_block_data`qw2_run_blocks_b ; 1
  case. 'qwen3' do. qw3_pre_build_block_data`qw3_run_blocks_b ; 1
  case. 'gemma3' do. gem3_pre_build_block_data`gem3_run_blocks_b ; %: mi_emb_len mi
  case. do. ('llm_loss: no gradient for architecture ' , llm_arch y) 13!:8 ] 10
  end.
)

NB. The block data is built from the tensors, so it is built again.
NB. (a put of one key fails in this J, so both go in twice)
llm_set_weights =: 4 : 0
  llm =. y
  at =. llm_all_tensors llm
  at =. x (1 + 4 * i. # x)} at
  (at ; < llm_block_data llm) put__llm 'all_tensors' ; 'block_data'
  build =. 0 { 0 {:: llm_grad_arch llm
  (at ; < build`:6 llm) put__llm 'all_tensors' ; 'block_data'
  ''
)

NB. x = llm ; tokens, y = the weights. The memory of keys and values is made as long
NB. as the text for the run, not as long as the context.
llm_loss =: 4 : 0
  'llm tokens' =. x
  y llm_set_weights llm
  'verbs scale' =. llm_grad_arch llm
  blocks =. 1 { verbs
  mi =. llm_mi llm
  cap =. kv_max_seq_g
  kv_max_seq_g =: <: # tokens
  kv_create (< mi_block_count mi) , (< mi_context_len mi) , (< mi_n_heads_kv mi) , < mi_head_dim mi
  emb =. 'token_embd.weight' get_tensor_cached_d llm
  out =. emb
  if. (< 'output.weight') e. llm_weight_names llm do. out =. 'output.weight' get_tensor_cached_d llm end.
  h =. scale * (}: tokens) emb_rows emb
  h =. > 0 { h blocks`:6 (< llm) , < 0
  h =. rms_norm_rows (< mi_rms_eps mi) , (< 'output_norm.weight' get_tensor_cached_d llm) , < h
  p =. (% +/)@:^@:(- >./)"1 h lm_head out
  kv_max_seq_g =: cap
  - (+/ % #) ^. ((}. tokens) + ({: $ p) * i. # p) { , p
)
