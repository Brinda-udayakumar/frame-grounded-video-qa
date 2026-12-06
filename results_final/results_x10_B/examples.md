# Example predictions

**x00001** (b80by3Xk_A8 01:38) What is the version of the transformers package shown in the installation output?  
gold: `4.26.1`
- b1: `NOT FOUND` X  (cited None)
- b3: `4.26.1` OK  (cited s005)

**x00003** (b80by3Xk_A8 01:38) What is the command used to install the transformers package?  
gold: `pip install transformers`
- b1: `NOT FOUND` X  (cited None)
- b3: `!pip install transformers` OK  (cited s002)

**x00004** (b80by3Xk_A8 01:20) What is the version of the transformers package installed?  
gold: `4.26.1`
- b1: `NOT FOUND` X  (cited None)
- b3: `4.26.1` OK  (cited s005)

**x00005** (b80by3Xk_A8 01:20) What is the Python version used in the installation paths?  
gold: `python3.8`
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s005)

**x00006** (b80by3Xk_A8 01:20) What is the URL for the PyPI index used in the installation?  
gold: `https://pypi.org/simple`
- b1: `NOT FOUND` X  (cited None)
- b3: `https://pypi.org/simple` OK  (cited s003)

**x00009** (b80by3Xk_A8 02:10) How many models are listed on this Hugging Face page?  
gold: `133,367`
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s021)

**x00011** (b80by3Xk_A8 02:10) What is the name of the model listed at the top of the right column?  
gold: `prajjwal/bert-tiny`
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s021)
- video: `distilbert-base-cased` X  (cited None)

**x00013** (b80by3Xk_A8 02:40) What is the first item listed under 'Computer Vision'?  
gold: `Depth Estimation`
- b1: `NOT FOUND` X  (cited None)
- b3: `Depth Estimation` OK  (cited s021)

**x00015** (b80by3Xk_A8 04:40) How many model categories are listed under 'Multimodal'?  
gold: `4`
- b1: `NOT FOUND` X  (cited None)
- b3: `10` X  (cited s021)
- video: `2` X  (cited None)

**x00016** (b80by3Xk_A8 04:40) Which section contains 'Text Classification'?  
gold: `Natural Language Processing`
- b1: `NOT FOUND` X  (cited None)
- b3: `Text Classification` X  (cited s021)

**x00017** (b80by3Xk_A8 04:40) What is the first item under 'Computer Vision'?  
gold: `Depth Estimation`
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s021)

**x00018** (b80by3Xk_A8 02:48) How many models are listed in the main section of the page?  
gold: `105`
- b1: `3` X  (cited None)
- b3: `105` OK  (cited s011)

**x00020** (b80by3Xk_A8 02:48) What is the name of the filter option for sorting models?  
gold: `Sort: Most Downloads`
- b1: `NOT FOUND` X  (cited None)
- b3: `Most Downloads` X  (cited s011)

**x00021** (b80by3Xk_A8 00:48) What is the name of the first resource listed under 'additional resources'?  
gold: `Hugging Face Docs`
- b1: `NOT FOUND` X  (cited None)
- b3: `Hugging Face Docs` OK  (cited s001)

**x00022** (b80by3Xk_A8 00:48) Which command is used to install the 'datasets' package?  
gold: `!pip install datasets`
- b1: `NOT FOUND` X  (cited None)
- b3: `{"answer": "!pip install datasets", "screen": "S4 or S5 or S6 or S7 or S8 or S9 or S10 or S11 or S12 or S13 or S14 or S15 or S16 or S17 or S18 or S19 or S20 or S21 or S22 or S23 or S24 or S25 or S2` OK  (cited None)

**x00027** (b80by3Xk_A8 11:00) What is the maximum sequence length that the tokenizer was configured to handle in this example?  
gold: `UNANSWERABLE`
- b1: `NOT FOUND` OK  (cited None)
- b3: `NOT FOUND` OK  (cited s027)

**x00032** (b80by3Xk_A8 04:36) How many models are listed on the Hugging Face Models page?  
gold: `133,367`
- b1: `NOT FOUND` X  (cited None)
- b3: `105` X  (cited s011)

**x00033** (b80by3Xk_A8 04:36) What is the name of the model listed at the top of the left sidebar under 'Multimodal'?  
gold: `Feature Extraction`
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s021)

**x00034** (b80by3Xk_A8 03:52) What is the name of the tokenizer class imported from transformers?  
gold: `AutoTokenizer`
- b1: `auto-tokenizer` X  (cited None)
- b3: `AutoTokenizer` OK  (cited s019)

**x00036** (b80by3Xk_A8 03:52) What is the download progress percentage for the pytorch_model.bin file?  
gold: `7%`
- b1: `NOT FOUND` X  (cited None)
- b3: `100%` X  (cited s023)

**x00039** (b80by3Xk_A8 08:46) What is the ID of the SEP token?  
gold: `102`
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s027)

**x00043** (b80by3Xk_A8 04:02) What is the size of the downloaded pytorch_model.bin file?  
gold: `1.42G`
- b1: `NOT FOUND` X  (cited None)
- b3: `1.42G` OK  (cited s023)

**x00045** (b80by3Xk_A8 04:54) What is the size of the downloaded model file in gigabytes?  
gold: `1.42G`
- b1: `NOT FOUND` X  (cited None)
- b3: `1.42` OK  (cited None)

**x00046** (b80by3Xk_A8 04:54) What are the two labels used for prediction?  
gold: `['NEGATIVE', 'POSITIVE']`
- b1: `NOT FOUND` X  (cited None)
- b3: `['NEGATIVE', 'POSITIVE']` OK  (cited s023)
- video: `NEGATIVE, POSITIVE` OK  (cited None)

**x00047** (b80by3Xk_A8 04:54) What is the code to get the predicted class?  
gold: `torch.argmax(outputs.logits)`
- b1: `NOT FOUND` X  (cited None)
- b3: `prediction = torch.argmax(outputs.logits)` OK  (cited s027)

**x00048** (b80by3Xk_A8 07:40) What is the model_max_length for the DistilBertTokenizerFast?  
gold: `512`
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s029)

**x00049** (b80by3Xk_A8 07:40) What is the name of the tokenizer class shown in the code?  
gold: `DistilBertTokenizerFast`
- b1: `auto-tokenizer` X  (cited None)
- b3: `AutoTokenizer` X  (cited s019)

**x00050** (b80by3Xk_A8 07:40) What is the first token ID in the vanilla tokenization output?  
gold: `101`
- b1: `a number` X  (cited None)
- b3: `NOT FOUND` X  (cited s028)

**x00053** (b80by3Xk_A8 07:58) What is the model's maximum sequence length?  
gold: `512`
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s027)

**x00054** (b80by3Xk_A8 07:58) What is the first token ID in the output?  
gold: `101`
- b1: `a number` X  (cited None)
- b3: `0` X  (cited s025)

**x00059** (b80by3Xk_A8 17:02) What is the code snippet shown for loading a pre-trained model?  
gold: `model = AutoModel.from_pretrained("bert-base-cased")`
- b1: `auto_model for sequence classification` X  (cited None)
- b3: `NOT FOUND` X  (cited s027)
- video: `from transformers import AutoTokenizer, AutoModelForSequenceClassification` X  (cited None)

**x00060** (b80by3Xk_A8 08:14) What is the model_max_length parameter value for the tokenizer?  
gold: `512`
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s027)

**x00061** (b80by3Xk_A8 08:14) What is the name of the tokenizer class used?  
gold: `DistilBertTokenizerFast`
- b1: `auto-tokenizer` X  (cited None)
- b3: `AutoTokenizer` X  (cited s019)

**x00062** (b80by3Xk_A8 08:14) What is the first token ID in the tokenized output?  
gold: `101`
- b1: `a number` X  (cited None)
- b3: `0` X  (cited s025)

**x00063** (b80by3Xk_A8 04:46) How many main navigation links are listed at the top of the webpage?  
gold: `6`
- b1: `NOT FOUND` X  (cited None)
- b3: `7` X  (cited s020)
- video: `6` OK  (cited None)

**x00064** (b80by3Xk_A8 04:46) What is the name of the left sidebar section that contains 'Text Classification'?  
gold: `Natural Language Processing`
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s021)

**x00066** (b80by3Xk_A8 01:42) What Python module is imported for numerical operations?  
gold: `numpy`
- b1: `NOT FOUND` X  (cited None)
- b3: `numpy` OK  (cited s005)

**x00067** (b80by3Xk_A8 01:42) What is the default indentation level in the print_encoding function?  
gold: `4`
- b1: `NOT FOUND` X  (cited None)
- b3: `4` OK  (cited s024)
- video: `4 spaces` OK  (cited None)

**x00068** (b80by3Xk_A8 01:42) Which library is used for plotting graphs in this code?  
gold: `matplotlib`
- b1: `NOT FOUND` X  (cited None)
- b3: `matplotlib` OK  (cited s024)

**x00069** (b80by3Xk_A8 06:50) What is the model name used in the tokenizer examples?  
gold: `distilbert-base-cased`
- b1: `NOT FOUND` X  (cited None)
- b3: `sentiment-roberta-large-english` X  (cited s015)
