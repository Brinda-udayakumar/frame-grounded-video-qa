# Example predictions

**x00001** (b80by3Xk_A8 01:38) What is the version of the transformers package shown in the installation output?  
gold: `4.26.1`
- v2: `4.26.1` OK  (cited s005)
- oracle: `4.26.1` OK  (cited s005)

**x00003** (b80by3Xk_A8 01:38) What is the command used to install the transformers package?  
gold: `pip install transformers`
- v2: `!pip install transformers` OK  (cited s003)
- oracle: `pip install transformers` OK  (cited s005)

**x00004** (b80by3Xk_A8 01:20) What is the version of the transformers package installed?  
gold: `4.26.1`
- v2: `4.26.1` OK  (cited s002)
- oracle: `4.26.1` OK  (cited s004)

**x00005** (b80by3Xk_A8 01:20) What is the Python version used in the installation paths?  
gold: `python3.8`
- v2: `3.8` OK  (cited s002)
- oracle: `3.8` OK  (cited s004)

**x00006** (b80by3Xk_A8 01:20) What is the URL for the PyPI index used in the installation?  
gold: `https://pypi.org/simple`
- v2: `https://pypi.org/simple` OK  (cited s004)
- oracle: `https://pypi.org/simple` OK  (cited s004)

**x00009** (b80by3Xk_A8 02:10) How many models are listed on this Hugging Face page?  
gold: `133,367`
- v2: `133,367` OK  (cited s010)
- oracle: `133,367` OK  (cited s009)

**x00011** (b80by3Xk_A8 02:10) What is the name of the model listed at the top of the right column?  
gold: `prajjwal/bert-tiny`
- v2: `facebook/bart-large-mnli` X  (cited s012)
- oracle: `bert-base-uncased` X  (cited s009)

**x00013** (b80by3Xk_A8 02:40) What is the first item listed under 'Computer Vision'?  
gold: `Depth Estimation`
- v2: `Depth Estimation` OK  (cited s011)
- oracle: `Depth Estimation` OK  (cited s010)

**x00015** (b80by3Xk_A8 04:40) How many model categories are listed under 'Multimodal'?  
gold: `4`
- v2: `5` X  (cited s009)
- oracle: `5` X  (cited s020)

**x00016** (b80by3Xk_A8 04:40) Which section contains 'Text Classification'?  
gold: `Natural Language Processing`
- v2: `Natural Language Processing` OK  (cited s019)
- oracle: `Natural Language Processing` OK  (cited s020)

**x00017** (b80by3Xk_A8 04:40) What is the first item under 'Computer Vision'?  
gold: `Depth Estimation`
- v2: `Depth Estimation` OK  (cited s021)
- oracle: `Depth Estimation` OK  (cited s020)

**x00018** (b80by3Xk_A8 02:48) How many models are listed in the main section of the page?  
gold: `105`
- v2: `133,367` X  (cited s010)
- oracle: `105` OK  (cited s011)

**x00020** (b80by3Xk_A8 02:48) What is the name of the filter option for sorting models?  
gold: `Sort: Most Downloads`
- v2: `Sort: Most Downloads` OK  (cited s019)
- oracle: `Sort: Most Downloads` OK  (cited s011)

**x00021** (b80by3Xk_A8 00:48) What is the name of the first resource listed under 'additional resources'?  
gold: `Hugging Face Docs`
- v2: `Hugging Face Docs` OK  (cited s002)
- oracle: `Hugging Face Docs` OK  (cited s002)

**x00022** (b80by3Xk_A8 00:48) Which command is used to install the 'datasets' package?  
gold: `!pip install datasets`
- v2: `!pip install datasets` OK  (cited s005)
- oracle: `!pip install datasets` OK  (cited s002)

**x00027** (b80by3Xk_A8 11:00) What is the maximum sequence length that the tokenizer was configured to handle in this example?  
gold: `UNANSWERABLE`
- v2: `512` X  (cited s034)
- oracle: `NOT FOUND` OK  (cited s048)

**x00032** (b80by3Xk_A8 04:36) How many models are listed on the Hugging Face Models page?  
gold: `133,367`
- v2: `133,367` OK  (cited s009)
- oracle: `133,367` OK  (cited s019)

**x00033** (b80by3Xk_A8 04:36) What is the name of the model listed at the top of the left sidebar under 'Multimodal'?  
gold: `Feature Extraction`
- v2: `Feature Extraction` OK  (cited s009)
- oracle: `Feature Extraction` OK  (cited s019)

**x00034** (b80by3Xk_A8 03:52) What is the name of the tokenizer class imported from transformers?  
gold: `AutoTokenizer`
- v2: `DistilBertTokenizer` X  (cited s034)
- oracle: `AutoTokenizer` OK  (cited s017)

**x00036** (b80by3Xk_A8 03:52) What is the download progress percentage for the pytorch_model.bin file?  
gold: `7%`
- v2: `100%` X  (cited s022)
- oracle: `7%` OK  (cited s017)

**x00039** (b80by3Xk_A8 08:46) What is the ID of the SEP token?  
gold: `102`
- v2: `102` OK  (cited s039)
- oracle: `102` OK  (cited s037)

**x00043** (b80by3Xk_A8 04:02) What is the size of the downloaded pytorch_model.bin file?  
gold: `1.42G`
- v2: `263M` X  (cited s081)
- oracle: `1.42G` OK  (cited s018)

**x00045** (b80by3Xk_A8 04:54) What is the size of the downloaded model file in gigabytes?  
gold: `1.42G`
- v2: `1.42` OK  (cited s017)
- oracle: `1.42` OK  (cited s022)

**x00046** (b80by3Xk_A8 04:54) What are the two labels used for prediction?  
gold: `['NEGATIVE', 'POSITIVE']`
- v2: `['NEGATIVE', 'POSITIVE']` OK  (cited s014)
- oracle: `['NEGATIVE', 'POSITIVE']` OK  (cited s022)

**x00047** (b80by3Xk_A8 04:54) What is the code to get the predicted class?  
gold: `torch.argmax(outputs.logits)`
- v2: `prediction = torch.argmax(outputs.logits)` OK  (cited s025)
- oracle: `prediction = torch.argmax(outputs.logits)` OK  (cited s022)

**x00048** (b80by3Xk_A8 07:40) What is the model_max_length for the DistilBertTokenizerFast?  
gold: `512`
- v2: `512` OK  (cited s035)
- oracle: `512` OK  (cited s033)

**x00049** (b80by3Xk_A8 07:40) What is the name of the tokenizer class shown in the code?  
gold: `DistilBertTokenizerFast`
- v2: `AutoTokenizer` X  (cited s029)
- oracle: `DistilBertTokenizerFast` OK  (cited s033)

**x00050** (b80by3Xk_A8 07:40) What is the first token ID in the vanilla tokenization output?  
gold: `101`
- v2: `[101]` OK  (cited s035)
- oracle: `101` OK  (cited s033)

**x00053** (b80by3Xk_A8 07:58) What is the model's maximum sequence length?  
gold: `512`
- v2: `512` OK  (cited s034)
- oracle: `512` OK  (cited s034)

**x00054** (b80by3Xk_A8 07:58) What is the first token ID in the output?  
gold: `101`
- v2: `[101]` OK  (cited s055)
- oracle: `101` OK  (cited s034)

**x00059** (b80by3Xk_A8 17:02) What is the code snippet shown for loading a pre-trained model?  
gold: `model = AutoModel.from_pretrained("bert-base-cased")`
- v2: `from transformers import AutoModelForSequenceClassification, DistilBertForSequenceClassification
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-cased', num_labels=2)
model = AutoModelForSequenceClassification.from_pretrained('distilbert-base-cased', num_labels=2)` X  (cited s073)
- oracle: `model = AutoModel.from_pretrained('bert-base-cased')` OK  (cited s072)

**x00060** (b80by3Xk_A8 08:14) What is the model_max_length parameter value for the tokenizer?  
gold: `512`
- v2: `512` OK  (cited s035)
- oracle: `512` OK  (cited s035)

**x00061** (b80by3Xk_A8 08:14) What is the name of the tokenizer class used?  
gold: `DistilBertTokenizerFast`
- v2: `AutoTokenizer` X  (cited s015)
- oracle: `DistilBertTokenizerFast` OK  (cited s035)

**x00062** (b80by3Xk_A8 08:14) What is the first token ID in the tokenized output?  
gold: `101`
- v2: `[101]` OK  (cited s037)
- oracle: `101` OK  (cited s035)

**x00063** (b80by3Xk_A8 04:46) How many main navigation links are listed at the top of the webpage?  
gold: `6`
- v2: `6` OK  (cited s020)
- oracle: `6` OK  (cited s021)

**x00064** (b80by3Xk_A8 04:46) What is the name of the left sidebar section that contains 'Text Classification'?  
gold: `Natural Language Processing`
- v2: `Natural Language Processing` OK  (cited s010)
- oracle: `Natural Language Processing` OK  (cited s021)

**x00066** (b80by3Xk_A8 01:42) What Python module is imported for numerical operations?  
gold: `numpy`
- v2: `numpy` OK  (cited s005)
- oracle: `numpy` OK  (cited s006)

**x00067** (b80by3Xk_A8 01:42) What is the default indentation level in the print_encoding function?  
gold: `4`
- v2: `4` OK  (cited s006)
- oracle: `4` OK  (cited s006)

**x00068** (b80by3Xk_A8 01:42) Which library is used for plotting graphs in this code?  
gold: `matplotlib`
- v2: `matplotlib` OK  (cited s004)
- oracle: `matplotlib` OK  (cited s006)

**x00069** (b80by3Xk_A8 06:50) What is the model name used in the tokenizer examples?  
gold: `distilbert-base-cased`
- v2: `distilbert-base-cased` OK  (cited s031)
- oracle: `distilbert-base-cased` OK  (cited s031)
