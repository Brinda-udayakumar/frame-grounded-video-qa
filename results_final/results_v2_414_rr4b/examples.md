# Example predictions

**q0001** (b80by3Xk_A8 01:38) What is the version of the transformers package installed?  
gold: `4.26.1`
- v2: `4.26.1` OK  (cited s002)

**q0002** (b80by3Xk_A8 01:20) What is the version of the transformers package installed?  
gold: `4.26.1`
- v2: `4.26.1` OK  (cited s002)

**q0004** (b80by3Xk_A8 01:14) What command is shown to install the transformers library?  
gold: `pip install transformers`
- v2: `!pip install transformers` OK  (cited s004)

**q0006** (b80by3Xk_A8 02:40) What is the name of the section that includes 'Text Classification' and 'Token Classification'?  
gold: `Natural Language Processing`
- v2: `Natural Language Processing` OK  (cited s011)

**q0007** (b80by3Xk_A8 02:40) What is the total number of models listed under the 'Text Classification' task category on the Hugging Face Models page?  
gold: `UNANSWERABLE`
- v2: `2` X  (cited s011)

**q0008** (b80by3Xk_A8 04:40) What is the name of the search bar placeholder text?  
gold: `Search models, datasets, users...`
- v2: `Search models, datasets, users...` OK  (cited s010)

**q0010** (b80by3Xk_A8 04:40) How many models in the list have been updated in the last 30 days?  
gold: `UNANSWERABLE`
- v2: `1` X  (cited s012)

**q0011** (b80by3Xk_A8 02:48) How many models are listed in the main section of the page?  
gold: `105`
- v2: `133,367` X  (cited s010)

**q0014** (b80by3Xk_A8 00:48) What is the name of the first resource listed under 'additional resources'?  
gold: `Hugging Face Docs`
- v2: `Hugging Face Docs` OK  (cited s002)

**q0015** (b80by3Xk_A8 00:48) What command was used to install the 'transformers' package?  
gold: `!pip install transformers`
- v2: `!pip install transformers` OK  (cited s004)

**q0018** (b80by3Xk_A8 11:00) What is the value of the first token in the first sequence of input_ids?  
gold: `101`
- v2: `101` OK  (cited s038)

**q0019** (b80by3Xk_A8 11:00) What is the maximum sequence length that the tokenizer was configured to handle in this example?  
gold: `UNANSWERABLE`
- v2: `512` X  (cited s034)

**q0021** (b80by3Xk_A8 02:54) Which category is listed under 'Computer Vision' but not under 'Natural Language Processing'?  
gold: `Object Detection`
- v2: `NOT FOUND` X  (cited s009)

**q0023** (b80by3Xk_A8 04:36) How many models are listed on the Hugging Face Models page?  
gold: `133,367`
- v2: `133,367` OK  (cited s009)

**q0024** (b80by3Xk_A8 04:36) What is the name of the model that appears first in the list?  
gold: `bert-base-uncased`
- v2: `bert-base-uncased` OK  (cited s009)

**q0025** (b80by3Xk_A8 03:52) What is the name of the tokenizer class imported from transformers?  
gold: `AutoTokenizer`
- v2: `DistilBertTokenizer` X  (cited s034)

**q0027** (b80by3Xk_A8 08:46) What is the ID of the [CLS] token in the tokenizer?  
gold: `101`
- v2: `101` OK  (cited s043)

**q0028** (b80by3Xk_A8 08:46) What is the ID of the [SEP] token in the tokenizer?  
gold: `102`
- v2: `102` OK  (cited s043)

**q0030** (b80by3Xk_A8 04:02) What is the name of the tokenizer class imported from transformers?  
gold: `AutoTokenizer`
- v2: `DistilBertTokenizer` X  (cited s034)

**q0033** (b80by3Xk_A8 04:54) What is the size of the downloaded model file in gigabytes?  
gold: `1.42G`
- v2: `1.42` OK  (cited s017)

**q0035** (b80by3Xk_A8 07:40) What is the model_max_length for the DistilBertTokenizerFast?  
gold: `512`
- v2: `512` OK  (cited s035)

**q0038** (b80by3Xk_A8 07:58) What is the model_max_length parameter value for the DistilBertTokenizerFast?  
gold: `512`
- v2: `512` OK  (cited s035)

**q0039** (b80by3Xk_A8 07:58) What is the first token ID in the input_ids list shown under 'Vanilla Tokenization'?  
gold: `101`
- v2: `[101]` OK  (cited s036)

**q0041** (b80by3Xk_A8 17:02) What is the code snippet shown for loading a pre-trained model?  
gold: `model = AutoModel.from_pretrained("bert-base-cased")`
- v2: `from transformers import AutoModelForSequenceClassification, DistilBertForSequenceClassification
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-cased', num_labels=2)
model = AutoModelForSequenceClassification.from_pretrained('distilbert-base-cased', num_labels=2)` X  (cited s073)

**q0042** (b80by3Xk_A8 08:14) What is the model_max_length parameter value for the tokenizer?  
gold: `512`
- v2: `512` OK  (cited s035)

**q0043** (b80by3Xk_A8 08:14) What is the name of the tokenizer class used in the code?  
gold: `DistilBertTokenizerFast`
- v2: `AutoTokenizer` X  (cited s034)

**q0047** (STjW3eH0Cik 19:36) What is the value at the root of the minimax tree?  
gold: `18`
- v2: `2` X  (cited s078)

**q0053** (STjW3eH0Cik 15:58) What is the specific year the British Museum implemented the 'Look Ahead as Far as Possible' rule?  
gold: `UNANSWERABLE`
- v2: `NOT FOUND` OK  (cited None)

**q0054** (STjW3eH0Cik 06:22) What is the third item listed under 'WAYS TO PLAY' on the blackboard?  
gold: `PROGRESSIVE DEEPENING`
- v2: `α-β` X  (cited s041)

**q0055** (STjW3eH0Cik 06:22) What is the mathematical formula written in the center of the blackboard?  
gold: `∑_{i=1}^{n} f(x_i, y_i, z_i)`
- v2: `$\sum = g(f_1, f_2, \cdots f_n)$` OK  (cited s030)

**q0056** (STjW3eH0Cik 00:00) What is the course number and semester shown on the slide?  
gold: `6.034, Fall 2010`
- v2: `6.034, Fall 2010` OK  (cited s000)

**q0057** (STjW3eH0Cik 00:00) Which professor is listed as teaching this course?  
gold: `Patrick H. Winston`
- v2: `Patrick H. Winston` OK  (cited s000)

**q0058** (STjW3eH0Cik 00:00) What was the exact duration of Lecture 6 in minutes?  
gold: `UNANSWERABLE`
- v2: `NOT FOUND` OK  (cited s073)

**q0060** (STjW3eH0Cik 13:36) What is the name of the principle listed third on the right side of the board?  
gold: `ANYTIME ALGORITHMS`
- v2: `ANYTIME ALGORITHMS` OK  (cited s064)

**q0062** (STjW3eH0Cik 13:28) Which principle is listed third on the right side of the board?  
gold: `ANYTIME ALGORITHMS`
- v2: `ANYTIME ALGORITHMS` OK  (cited s064)

**q0064** (STjW3eH0Cik 12:14) What is the third item listed on the slide?  
gold: `ANYTIME ALGORITHMS`
- v2: `α-β` X  (cited s070)

**q0068** (STjW3eH0Cik 08:04) What is the name of the search technique listed as the third item under 'WAYS TO PLAY'?  
gold: `PROGRESSIVE DEEPENING`
- v2: `LOOK AHEAD & EVALUATE` X  (cited s042)

**q0072** (STjW3eH0Cik 13:52) What is the word written above the tree diagram on the right side of the slide?  
gold: `LINEAR SCALING`
- v2: `BRANCHING FACTOR` X  (cited s048)

**q0073** (STjW3eH0Cik 00:38) What is the first item listed on the slide?  
gold: `MARSHALL ARTS PRINCIPLE`
- v2: `WAYS TO PLAY` X  (cited s070)

**q0074** (STjW3eH0Cik 00:38) What is the second item listed on the slide?  
gold: `ANYTIME ALGORITHMS`
- v2: `MINIMAX` X  (cited s070)
