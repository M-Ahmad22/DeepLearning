from tensorflow.keras.preprocessing.text import text_to_word_sequence
text = 'I am the Owner of MATalogics, I will succeed one day.'
result = text_to_word_sequence(text)
print("Result of Text-Word Sequence: ", result)

from tensorflow.keras.preprocessing.text import one_hot
words = set(text_to_word_sequence(text))
vocab_size = len(words)
print("Vocabulary Size: ", vocab_size)

oneHot = one_hot(text, round(vocab_size*1.5))
print("One Hot Representation: ", oneHot)

# by one hot we had to keep the dict record on the data to ignore this we will use ht hashing trick
from tensorflow.keras.preprocessing.text import hashing_trick
result = hashing_trick(text, round(vocab_size*1.5), hash_function = 'md5')
print("Hashing Trick Representation: ", result)

# tockenizerApi is just to preparing the text document both raw and numeric 
from tensorflow.keras.preprocessing.text import Tokenizer

# word_count = 
# word_docs = 
# word_index = 
# document_count = 

docs = [
    "Well Done!", "Good Job!", "Excellent!", "Nice Work!", "Great Work!" ,  "MATalogics Work And Work!"
]

tock = Tokenizer()
tock.fit_on_texts(docs)
print("Tokenizer Word Count  :", tock.word_counts)
print("Tokenizer Word docs  :", tock.word_docs)
print("Tokenizer Word index  :", tock.word_index)
print("Tokenizer Index Word   :", tock.index_word)
print("Tokenizer Document Count  :", tock.document_count)

TockWordMatrix = tock.texts_to_matrix(docs, mode='count')
print("Tokenizer Word Matrix  :", TockWordMatrix)

from tensorflow.keras.preprocessing.sequence import pad_sequences

train_data = [
    "MATalogics is A Startup.",
    "MATalogics is A Startup Company."
    "MATalogics Offer Web & Mobile Development."
    "MATalogics Also Offer AI Based Services, AI/ML/DL/GEN-AI/NLP/HuggingFace."
]
test_data = [
    "A new Startup Named MATalogics",
    "MATalogics is a Software House."
    "MATalogics Offer AI Automation, Chatbots etc."
    "MATalogics is A Ai Powered Startup."
]

num_words = 1000
oov_token = "<UNK>"
pad_type = 'post'
trunc_type = 'post'

tokenizer = Tokenizer(num_words = num_words ,oov_token = oov_token)
tokenizer.fit_on_texts(train_data)
wordIndex = tokenizer.word_index
print("Tokenizer Word Index  :", wordIndex)

trainSeq = tokenizer.texts_to_sequences(train_data)
print("Tokenizer Train Sequence  :", trainSeq)

maxlen = max([len(x) for x in trainSeq])
print("Tokenizer Max Length  :", maxlen)
train_padding = pad_sequences(trainSeq,padding= pad_type, truncating= trunc_type, maxlen=maxlen)
print("Tokenizer Train Padding  :", train_padding)