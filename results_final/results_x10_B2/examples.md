# Example predictions

**x00001** (b80by3Xk_A8 01:38) What is the version of the transformers package shown in the installation output?  
gold: `4.26.1`

**x00003** (b80by3Xk_A8 01:38) What is the command used to install the transformers package?  
gold: `pip install transformers`

**x00004** (b80by3Xk_A8 01:20) What is the version of the transformers package installed?  
gold: `4.26.1`

**x00005** (b80by3Xk_A8 01:20) What is the Python version used in the installation paths?  
gold: `python3.8`

**x00006** (b80by3Xk_A8 01:20) What is the URL for the PyPI index used in the installation?  
gold: `https://pypi.org/simple`

**x00009** (b80by3Xk_A8 02:10) How many models are listed on this Hugging Face page?  
gold: `133,367`

**x00011** (b80by3Xk_A8 02:10) What is the name of the model listed at the top of the right column?  
gold: `prajjwal/bert-tiny`
- video: `bert-base-uncased` X  (cited None)

**x00013** (b80by3Xk_A8 02:40) What is the first item listed under 'Computer Vision'?  
gold: `Depth Estimation`

**x00015** (b80by3Xk_A8 04:40) How many model categories are listed under 'Multimodal'?  
gold: `4`
- video: `4` OK  (cited None)

**x00016** (b80by3Xk_A8 04:40) Which section contains 'Text Classification'?  
gold: `Natural Language Processing`

**x00017** (b80by3Xk_A8 04:40) What is the first item under 'Computer Vision'?  
gold: `Depth Estimation`

**x00018** (b80by3Xk_A8 02:48) How many models are listed in the main section of the page?  
gold: `105`

**x00020** (b80by3Xk_A8 02:48) What is the name of the filter option for sorting models?  
gold: `Sort: Most Downloads`

**x00021** (b80by3Xk_A8 00:48) What is the name of the first resource listed under 'additional resources'?  
gold: `Hugging Face Docs`

**x00022** (b80by3Xk_A8 00:48) Which command is used to install the 'datasets' package?  
gold: `!pip install datasets`

**x00027** (b80by3Xk_A8 11:00) What is the maximum sequence length that the tokenizer was configured to handle in this example?  
gold: `UNANSWERABLE`

**x00032** (b80by3Xk_A8 04:36) How many models are listed on the Hugging Face Models page?  
gold: `133,367`

**x00033** (b80by3Xk_A8 04:36) What is the name of the model listed at the top of the left sidebar under 'Multimodal'?  
gold: `Feature Extraction`

**x00034** (b80by3Xk_A8 03:52) What is the name of the tokenizer class imported from transformers?  
gold: `AutoTokenizer`

**x00036** (b80by3Xk_A8 03:52) What is the download progress percentage for the pytorch_model.bin file?  
gold: `7%`

**x00039** (b80by3Xk_A8 08:46) What is the ID of the SEP token?  
gold: `102`

**x00043** (b80by3Xk_A8 04:02) What is the size of the downloaded pytorch_model.bin file?  
gold: `1.42G`

**x00045** (b80by3Xk_A8 04:54) What is the size of the downloaded model file in gigabytes?  
gold: `1.42G`

**x00046** (b80by3Xk_A8 04:54) What are the two labels used for prediction?  
gold: `['NEGATIVE', 'POSITIVE']`
- video: `NEGATIVE` X  (cited None)

**x00047** (b80by3Xk_A8 04:54) What is the code to get the predicted class?  
gold: `torch.argmax(outputs.logits)`

**x00048** (b80by3Xk_A8 07:40) What is the model_max_length for the DistilBertTokenizerFast?  
gold: `512`

**x00049** (b80by3Xk_A8 07:40) What is the name of the tokenizer class shown in the code?  
gold: `DistilBertTokenizerFast`

**x00050** (b80by3Xk_A8 07:40) What is the first token ID in the vanilla tokenization output?  
gold: `101`

**x00053** (b80by3Xk_A8 07:58) What is the model's maximum sequence length?  
gold: `512`

**x00054** (b80by3Xk_A8 07:58) What is the first token ID in the output?  
gold: `101`

**x00059** (b80by3Xk_A8 17:02) What is the code snippet shown for loading a pre-trained model?  
gold: `model = AutoModel.from_pretrained("bert-base-cased")`
- video: `from transformers import AutoModelForSequenceClassification, DistilBertForSequenceClassification` X  (cited None)

**x00060** (b80by3Xk_A8 08:14) What is the model_max_length parameter value for the tokenizer?  
gold: `512`

**x00061** (b80by3Xk_A8 08:14) What is the name of the tokenizer class used?  
gold: `DistilBertTokenizerFast`

**x00062** (b80by3Xk_A8 08:14) What is the first token ID in the tokenized output?  
gold: `101`

**x00063** (b80by3Xk_A8 04:46) How many main navigation links are listed at the top of the webpage?  
gold: `6`
- video: `7` X  (cited None)

**x00064** (b80by3Xk_A8 04:46) What is the name of the left sidebar section that contains 'Text Classification'?  
gold: `Natural Language Processing`

**x00066** (b80by3Xk_A8 01:42) What Python module is imported for numerical operations?  
gold: `numpy`

**x00067** (b80by3Xk_A8 01:42) What is the default indentation level in the print_encoding function?  
gold: `4`
- video: `6s` X  (cited None)

**x00068** (b80by3Xk_A8 01:42) Which library is used for plotting graphs in this code?  
gold: `matplotlib`

**x00069** (b80by3Xk_A8 06:50) What is the model name used in the tokenizer examples?  
gold: `distilbert-base-cased`
