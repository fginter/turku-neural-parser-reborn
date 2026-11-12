"""Build a tiny random ModernBERT + BPE tokenizer for offline smoke tests."""
import sys
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, processors
from transformers import PreTrainedTokenizerFast, ModernBertConfig, ModernBertModel
sys.path.insert(0, ".")
from udmono.conllu import read_conllu

out, paths = sys.argv[1], sys.argv[2:]
texts = [s.text_and_spans()[0] for p in paths for s in read_conllu(p)]
tk = Tokenizer(models.BPE(unk_token="[UNK]"))
tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()])
tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=4000, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
hf = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
hf.save_pretrained(out)
cfg = ModernBertConfig(vocab_size=4000, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                       max_position_embeddings=1024, pad_token_id=0, bos_token_id=2, eos_token_id=3, cls_token_id=2, sep_token_id=3,
                       global_attn_every_n_layers=3, local_attention=128, reference_compile=False)
ModernBertModel(cfg).save_pretrained(out)
print("saved", out)
