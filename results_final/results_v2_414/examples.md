# Example predictions

**q0001** (b80by3Xk_A8 01:38) What is the version of the transformers package installed?  
gold: `4.26.1`
- v2: `4.26.1` OK  (cited s002)
- v2_k5: `4.26.1` OK  (cited s002)
- video: `4.0.0` X  (cited None)
- ours: `4.26.1` OK  (cited s004)
- b1: `NOT FOUND` X  (cited None)
- b3: `4.26.1` OK  (cited s005)
- oracle: `4.26.1` OK  (cited s005)

**q0002** (b80by3Xk_A8 01:20) What is the version of the transformers package installed?  
gold: `4.26.1`
- v2: `4.26.1` OK  (cited s002)
- v2_k5: `4.26.1` OK  (cited s002)
- video: `4.0.0` X  (cited None)
- ours: `4.26.1` OK  (cited s004)
- b1: `NOT FOUND` X  (cited None)
- b3: `4.26.1` OK  (cited s005)
- oracle: `4.26.1` OK  (cited s004)

**q0004** (b80by3Xk_A8 01:14) What command is shown to install the transformers library?  
gold: `pip install transformers`
- v2: `!pip install transformers` OK  (cited s004)
- v2_k5: `!pip install transformers` OK  (cited s004)
- video: `pip install transformers` OK  (cited None)
- ours: `!pip install transformers` OK  (cited s004)
- b1: `NOT FOUND` X  (cited None)
- b3: `!pip install transformers` OK  (cited s002)
- oracle: `pip install transformers` OK  (cited s003)

**q0006** (b80by3Xk_A8 02:40) What is the name of the section that includes 'Text Classification' and 'Token Classification'?  
gold: `Natural Language Processing`
- v2: `Natural Language Processing` OK  (cited s019)
- v2_k5: `Natural Language Processing` OK  (cited s019)
- video: `SequenceClassification` X  (cited None)
- ours: `Natural Language Processing` OK  (cited s021)
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited None)
- oracle: `Natural Language Processing` OK  (cited s010)

**q0007** (b80by3Xk_A8 02:40) What is the total number of models listed under the 'Text Classification' task category on the Hugging Face Models page?  
gold: `UNANSWERABLE`
- v2: `2` X  (cited s021)
- v2_k5: `2` X  (cited s021)
- video: `1` X  (cited None)
- ours: `NOT FOUND` OK  (cited None)
- b1: `NOT FOUND` OK  (cited None)
- b3: `NOT FOUND` OK  (cited s021)
- oracle: `1` X  (cited s010)

**q0008** (b80by3Xk_A8 04:40) What is the name of the search bar placeholder text?  
gold: `Search models, datasets, users...`
- v2: `Search models, datasets, users...` OK  (cited s011)
- v2_k5: `Search models, datasets, users...` OK  (cited s011)
- video: `Search for models, datasets, spaces, papers, tutorials, and more` X  (cited None)
- ours: `Search models, datasets, users...` OK  (cited s021)
- b1: `NOT FOUND` X  (cited None)
- b3: `Search models, datasets, users...` OK  (cited s020)
- oracle: `Search models, datasets, users...` OK  (cited s020)

**q0010** (b80by3Xk_A8 04:40) How many models in the list have been updated in the last 30 days?  
gold: `UNANSWERABLE`
- v2: `1` X  (cited s012)
- v2_k5: `1` X  (cited s012)
- video: `NOT FOUND` OK  (cited None)
- ours: `1` X  (cited s019)
- b1: `NOT FOUND` OK  (cited None)
- b3: `NOT FOUND` OK  (cited s013)
- oracle: `15` X  (cited s020)

**q0011** (b80by3Xk_A8 02:48) How many models are listed in the main section of the page?  
gold: `105`
- v2: `5` X  (cited s062)
- v2_k5: `5` X  (cited s062)
- video: `10` X  (cited None)
- ours: `5` X  (cited s066)
- b1: `3` X  (cited None)
- b3: `105` OK  (cited s011)
- oracle: `105` OK  (cited s011)

**q0014** (b80by3Xk_A8 00:48) What is the name of the first resource listed under 'additional resources'?  
gold: `Hugging Face Docs`
- v2: `Hugging Face Docs` OK  (cited s002)
- v2_k5: `Hugging Face Docs` OK  (cited s002)
- video: `Hugging Face Docs` OK  (cited None)
- ours: `NOT FOUND` X  (cited s011)
- b1: `NOT FOUND` X  (cited None)
- b3: `Hugging Face Docs` OK  (cited s001)
- oracle: `Hugging Face Docs` OK  (cited s002)

**q0015** (b80by3Xk_A8 00:48) What command was used to install the 'transformers' package?  
gold: `!pip install transformers`
- v2: `!pip install transformers` OK  (cited s002)
- v2_k5: `!pip install transformers` OK  (cited s004)
- video: `pip install transformers` OK  (cited None)
- ours: `!pip install transformers` OK  (cited s004)
- b1: `NOT FOUND` X  (cited None)
- b3: `!pip install transformers` OK  (cited s002)
- oracle: `!pip install transformers` OK  (cited s002)

**q0018** (b80by3Xk_A8 11:00) What is the value of the first token in the first sequence of input_ids?  
gold: `101`
- v2: `101` OK  (cited s054)
- v2_k5: `101` OK  (cited s054)
- video: `[101]` OK  (cited None)
- ours: `101` OK  (cited s043)
- b1: `a number` X  (cited None)
- b3: `0` X  (cited s025)
- oracle: `101` OK  (cited s048)

**q0019** (b80by3Xk_A8 11:00) What is the maximum sequence length that the tokenizer was configured to handle in this example?  
gold: `UNANSWERABLE`
- v2: `512` X  (cited s034)
- v2_k5: `512` X  (cited s034)
- video: `128` X  (cited None)
- ours: `512` X  (cited s034)
- b1: `NOT FOUND` OK  (cited None)
- b3: `NOT FOUND` OK  (cited s027)
- oracle: `NOT FOUND` OK  (cited s048)

**q0021** (b80by3Xk_A8 02:54) Which category is listed under 'Computer Vision' but not under 'Natural Language Processing'?  
gold: `Object Detection`
- v2: `NOT FOUND` X  (cited s020)
- v2_k5: `NOT FOUND` X  (cited s020)
- video: `NOT FOUND` X  (cited None)
- ours: `NOT FOUND` X  (cited s081)
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s021)
- oracle: `Depth Estimation` X  (cited s012)

**q0023** (b80by3Xk_A8 04:36) How many models are listed on the Hugging Face Models page?  
gold: `133,367`
- v2: `133,367` OK  (cited s009)
- v2_k5: `133,367` OK  (cited s009)
- video: `10` X  (cited None)
- ours: `3` X  (cited s068)
- b1: `NOT FOUND` X  (cited None)
- b3: `105` X  (cited s011)
- oracle: `133,367` OK  (cited s019)

**q0024** (b80by3Xk_A8 04:36) What is the name of the model that appears first in the list?  
gold: `bert-base-uncased`
- v2: `DistilBertForSequenceClassification` X  (cited s080)
- v2_k5: `DistilBertForSequenceClassification` X  (cited s080)
- video: `DistilBERT` X  (cited None)
- ours: `Encoders (e.g. BERT)` X  (cited s069)
- b1: `BERT` X  (cited None)
- b3: `NOT FOUND` X  (cited None)
- oracle: `bert-base-uncased` OK  (cited s019)

**q0025** (b80by3Xk_A8 03:52) What is the name of the tokenizer class imported from transformers?  
gold: `AutoTokenizer`
- v2: `DistilBertTokenizer` X  (cited s030)
- v2_k5: `DistilBertTokenizer` X  (cited s030)
- video: `AutoTokenizer` OK  (cited None)
- ours: `DistilBertTokenizer` X  (cited s031)
- b1: `auto_tokenizer` X  (cited None)
- b3: `AutoTokenizer` OK  (cited s019)
- oracle: `AutoTokenizer` OK  (cited s017)

**q0027** (b80by3Xk_A8 08:46) What is the ID of the [CLS] token in the tokenizer?  
gold: `101`
- v2: `[101]` OK  (cited s039)
- v2_k5: `[101]` OK  (cited s039)
- video: `101` OK  (cited None)
- ours: `101` OK  (cited s053)
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s027)
- oracle: `101` OK  (cited s037)

**q0028** (b80by3Xk_A8 08:46) What is the ID of the [SEP] token in the tokenizer?  
gold: `102`
- v2: `102` OK  (cited s038)
- v2_k5: `102` OK  (cited s038)
- video: `102` OK  (cited None)
- ours: `102` OK  (cited s055)
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s027)
- oracle: `102` OK  (cited s037)

**q0030** (b80by3Xk_A8 04:02) What is the name of the tokenizer class imported from transformers?  
gold: `AutoTokenizer`
- v2: `DistilBertTokenizer` X  (cited s030)
- v2_k5: `DistilBertTokenizer` X  (cited s030)
- video: `AutoTokenizer` OK  (cited None)
- ours: `DistilBertTokenizer` X  (cited s031)
- b1: `auto_tokenizer` X  (cited None)
- b3: `AutoTokenizer` OK  (cited s019)
- oracle: `AutoTokenizer` OK  (cited s018)

**q0033** (b80by3Xk_A8 04:54) What is the size of the downloaded model file in gigabytes?  
gold: `1.42G`
- v2: `1.42` OK  (cited s081)
- v2_k5: `1.42` OK  (cited s081)
- video: `20` X  (cited None)
- ours: `263` X  (cited s081)
- b1: `NOT FOUND` X  (cited None)
- b3: `1.42` OK  (cited None)
- oracle: `1.42` OK  (cited s022)

**q0035** (b80by3Xk_A8 07:40) What is the model_max_length for the DistilBertTokenizerFast?  
gold: `512`
- v2: `512` OK  (cited s035)
- v2_k5: `512` OK  (cited s035)
- video: `128` X  (cited None)
- ours: `512` OK  (cited s032)
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s029)
- oracle: `512` OK  (cited s033)

**q0038** (b80by3Xk_A8 07:58) What is the model_max_length parameter value for the DistilBertTokenizerFast?  
gold: `512`
- v2: `512` OK  (cited s035)
- v2_k5: `512` OK  (cited s035)
- video: `128` X  (cited None)
- ours: `512` OK  (cited s033)
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s029)
- oracle: `512` OK  (cited s034)

**q0039** (b80by3Xk_A8 07:58) What is the first token ID in the input_ids list shown under 'Vanilla Tokenization'?  
gold: `101`
- v2: `[101]` OK  (cited s036)
- v2_k5: `[101]` OK  (cited s036)
- video: `[101]` OK  (cited None)
- ours: `[101]` OK  (cited s036)
- b1: `a number` X  (cited None)
- b3: `0` X  (cited s025)
- oracle: `101` OK  (cited s034)

**q0041** (b80by3Xk_A8 17:02) What is the code snippet shown for loading a pre-trained model?  
gold: `model = AutoModel.from_pretrained("bert-base-cased")`
- v2: `[ ] from transformers import AutoModelForSequenceClassification, DistilBertForSequenceClassification
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-cased', num_labels=2)
model = AutoModelForSequenceClassification.from_pretrained('distilbert-base-cased', num_labels=2)` X  (cited s070)
- v2_k5: `[ ] from transformers import AutoModelForSequenceClassification, DistilBertForSequenceClassification
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-cased', num_labels=2)
model = AutoModelForSequenceClassification.from_pretrained('distilbert-base-cased', num_labels=2)` X  (cited s070)
- video: `from transformers import AutoTokenizer, AutoModelForSequenceClassification` X  (cited None)
- ours: `from transformers import AutoModelForSequenceClassification, DistilBertForSequenceClassification
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-cased', num_labels=2)
model = AutoModelForSequenceClassification.from_pretrained('distilbert-base-cased', num_labels=2)` X  (cited s083)
- b1: `auto model for sequence classification` X  (cited None)
- b3: `NOT FOUND` X  (cited s027)
- oracle: `model = AutoModel.from_pretrained('bert-base-cased')` OK  (cited s072)

**q0042** (b80by3Xk_A8 08:14) What is the model_max_length parameter value for the tokenizer?  
gold: `512`
- v2: `512` OK  (cited s034)
- v2_k5: `512` OK  (cited s035)
- video: `128` X  (cited None)
- ours: `512` OK  (cited s033)
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s027)
- oracle: `512` OK  (cited s035)

**q0043** (b80by3Xk_A8 08:14) What is the name of the tokenizer class used in the code?  
gold: `DistilBertTokenizerFast`
- v2: `DistilBertTokenizer` X  (cited s030)
- v2_k5: `DistilBertTokenizer` X  (cited s030)
- video: `AutoTokenizer` X  (cited None)
- ours: `DistilBertTokenizer` X  (cited s034)
- b1: `NOT FOUND` X  (cited None)
- b3: `AutoTokenizer` X  (cited s019)
- oracle: `DistilBertTokenizerFast` OK  (cited s035)

**q0047** (STjW3eH0Cik 19:36) What is the value at the root of the minimax tree?  
gold: `18`
- v2: `18` OK  (cited s090)
- v2_k5: `18` OK  (cited s090)
- video: `2` X  (cited None)
- ours: `18` OK  (cited s090)
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s090)
- oracle: `18` OK  (cited s090)

**q0053** (STjW3eH0Cik 15:58) What is the specific year the British Museum implemented the 'Look Ahead as Far as Possible' rule?  
gold: `UNANSWERABLE`
- v2: `NOT FOUND` OK  (cited None)
- v2_k5: `NOT FOUND` OK  (cited None)
- video: `NOT FOUND` OK  (cited None)
- ours: `NOT FOUND` OK  (cited None)
- b1: `NOT FOUND` OK  (cited None)
- b3: `NOT FOUND` OK  (cited s073)
- oracle: `NOT FOUND` OK  (cited s073)

**q0054** (STjW3eH0Cik 06:22) What is the third item listed under 'WAYS TO PLAY' on the blackboard?  
gold: `PROGRESSIVE DEEPENING`
- v2: `α-β` X  (cited s040)
- v2_k5: `α-β` X  (cited s040)
- video: `α-β` X  (cited None)
- ours: `α-β` X  (cited s006)
- b1: `look ahead and evaluate` X  (cited None)
- b3: `LOOK AHEAD & EVALUATE` X  (cited s021)
- oracle: `PROGRESSIVE DEEPENING` OK  (cited s027)

**q0055** (STjW3eH0Cik 06:22) What is the mathematical formula written in the center of the blackboard?  
gold: `∑_{i=1}^{n} f(x_i, y_i, z_i)`
- v2: `S = g(f₁, f₂, ..., fₙ) = f₁ + f₂ + ... + fₙ` X  (cited s070)
- v2_k5: `S = g(f₁, f₂, ..., fₙ) = f₁ + f₂ + ... + fₙ` X  (cited s070)
- video: `S = g(f1, f2, f3) = p1f1 + p2f2 + ... + pnfn` OK  (cited None)
- ours: `S = g(f₁, f₂, ..., fₙ) = f₁ + f₂ + ... + fₙ` X  (cited s070)
- b1: `NOT FOUND` X  (cited None)
- b3: `$\sum_{i=1}^{n} f(x_i, y_i, z_i)$` OK  (cited s027)
- oracle: `{"answer": "\sum_{i=1}^{n} f(x_i, y_i, z_i)", "screen": "S1"}` OK  (cited None)

**q0056** (STjW3eH0Cik 00:00) What is the course number and semester shown on the slide?  
gold: `6.034, Fall 2010`
- v2: `6.034, Fall 2010` OK  (cited s000)
- v2_k5: `6.034, Fall 2010` OK  (cited s000)
- video: `NOT FOUND` X  (cited None)
- ours: `6.034, Fall 2010` OK  (cited None)
- b1: `NOT FOUND` X  (cited None)
- b3: `6.034` X  (cited None)
- oracle: `6.034, Fall 2010` OK  (cited s000)

**q0057** (STjW3eH0Cik 00:00) Which professor is listed as teaching this course?  
gold: `Patrick H. Winston`
- v2: `Patrick H. Winston` OK  (cited s000)
- v2_k5: `Patrick H. Winston` OK  (cited s000)
- video: `NOT FOUND` X  (cited None)
- ours: `NOT FOUND` X  (cited None)
- b1: `NOT FOUND` X  (cited None)
- b3: `Patrick H. Winston` OK  (cited None)
- oracle: `Patrick H. Winston` OK  (cited s000)

**q0058** (STjW3eH0Cik 00:00) What was the exact duration of Lecture 6 in minutes?  
gold: `UNANSWERABLE`
- v2: `NOT FOUND` OK  (cited None)
- v2_k5: `NOT FOUND` OK  (cited None)
- video: `NOT FOUND` OK  (cited None)
- ours: `NOT FOUND` OK  (cited None)
- b1: `NOT FOUND` OK  (cited None)
- b3: `NOT FOUND` OK  (cited None)
- oracle: `00:08` X  (cited None)

**q0060** (STjW3eH0Cik 13:36) What is the name of the principle listed third on the right side of the board?  
gold: `ANYTIME ALGORITHMS`
- v2: `ANYTIME ALGORITHMS` OK  (cited s064)
- v2_k5: `ANYTIME ALGORITHMS` OK  (cited s064)
- video: `MARSHALL ARTS PRINCIPLE` X  (cited None)
- ours: `MARSHALL ARTS PRINCIPLE` X  (cited s058)
- b1: `NOT FOUND` X  (cited None)
- b3: `ANYTIME ALGORITHMS` OK  (cited s000)
- oracle: `ANYTIME ALGORITHMS` OK  (cited s064)

**q0062** (STjW3eH0Cik 13:28) Which principle is listed third on the right side of the board?  
gold: `ANYTIME ALGORITHMS`
- v2: `ANYTIME ALGORITHMS` OK  (cited s064)
- v2_k5: `ANYTIME ALGORITHMS` OK  (cited s064)
- video: `MARSHALL ARTS PRINCIPLE` X  (cited None)
- ours: `ANYTIME ALGORITHMS` OK  (cited s058)
- b1: `a number` X  (cited None)
- b3: `ANYTIME ALGORITHMS` OK  (cited s000)
- oracle: `ANYTIME ALGORITHMS` OK  (cited None)

**q0064** (STjW3eH0Cik 12:14) What is the third item listed on the slide?  
gold: `ANYTIME ALGORITHMS`
- v2: `α-β` X  (cited s070)
- v2_k5: `α-β` X  (cited s070)
- video: `PROGRESSIVE DEEPENING` X  (cited None)
- ours: `α-β` X  (cited s070)
- b1: `formula` X  (cited None)
- b3: `LOOK AHEAD & EVALUATE` X  (cited s021)
- oracle: `DEAD HORSE PRINCIPLE` X  (cited s058)

**q0068** (STjW3eH0Cik 08:04) What is the name of the search technique listed as the third item under 'WAYS TO PLAY'?  
gold: `PROGRESSIVE DEEPENING`
- v2: `LOOK AHEAD & EVALUATE` X  (cited s041)
- v2_k5: `LOOK AHEAD & EVALUATE` X  (cited s041)
- video: `PROGRESSIVE DEEPENING` OK  (cited None)
- ours: `PROGRESSIVE DEEPENING` OK  (cited s013)
- b1: `Minimax` X  (cited None)
- b3: `LOOK AHEAD & EVALUATE` X  (cited s021)
- oracle: `α-β` X  (cited s036)

**q0072** (STjW3eH0Cik 13:52) What is the word written above the tree diagram on the right side of the slide?  
gold: `LINEAR SCALING`
- v2: `BRANCHING FACTOR` X  (cited s048)
- v2_k5: `BRANCHING FACTOR` X  (cited s048)
- video: `BRITISH MUSEUM` X  (cited None)
- ours: `MINIMAX ONLY` X  (cited s090)
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s090)
- oracle: `SEARCHING` X  (cited s065)

**q0073** (STjW3eH0Cik 00:38) What is the first item listed on the slide?  
gold: `MARSHALL ARTS PRINCIPLE`
- v2: `WAYS TO PLAY` X  (cited s070)
- v2_k5: `WAYS TO PLAY` X  (cited s070)
- video: `WAYS TO PLAY` X  (cited None)
- ours: `WAYS TO PLAY` X  (cited s070)
- b1: `NOT FOUND` X  (cited None)
- b3: `MIT` X  (cited s000)
- oracle: `MARSHALL ARTS PRINCIPLE` OK  (cited s001)

**q0074** (STjW3eH0Cik 00:38) What is the second item listed on the slide?  
gold: `ANYTIME ALGORITHMS`
- v2: `MINIMAX` X  (cited s070)
- v2_k5: `MINIMAX` X  (cited s070)
- video: `MINIMAX` X  (cited None)
- ours: `MINIMAX` X  (cited s070)
- b1: `NOT FOUND` X  (cited None)
- b3: `NOT FOUND` X  (cited s000)
- oracle: `ANYTIME ALGORITHMS` OK  (cited s001)
