<h1 align="center">Natural Language Processing with Hugging Face Transformers</h1>
<p align="center">Generative AI Guided Project - Cognitive Class by IBM</p>

<div align="center">

<img src="https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54">
<img src="https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white">

</div>

---

<h2> 
  <b>Name: Kennedi Yeo</b>
</h2>

<h2> 
  <b> My To Do :</b>
</h2>

---

## Example 1 - Sentiment Analysis

```python
# TODO :
classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
classifier("I am studying Artificial Intelligence at Infinite Learning, it is so exciting!")
```

Result : 

```python
[{'label': 'POSITIVE', 'score': 0.9998260140419006}]
```

Analysis on example 1:
Model sentiment analysis berhasil mengidentifikasi bahwa kalimat yang diberikan memiliki sentimen positif dengan tingkat kepercayaan yang sangat tinggi. Hal ini menunjukkan bahwa model mampu memahami konteks emosional dari teks secara akurat. Penggunaan kata seperti “exciting” menjadi indikator kuat dalam menentukan label positif. Secara keseluruhan, model bekerja dengan baik untuk analisis opini sederhana.


---

## Example 2 - Topic Classification

```python
# TODO :
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
classifier(
    "Financial Management Systems is an essential component in modern business applications that enables organizations to efficiently monitor cash flow, analyze financial transactions, and generate insightful reports, while supporting decision-making processes through accurate and real-time data processing",
    candidate_labels=["finance", "technology", "management"],
)
```

Result : 

```python
{'sequence': 'Financial Management Systems is an essential component in modern business applications that enables organizations to efficiently monitor cash flow, analyze financial transactions, and generate insightful reports, while supporting decision-making processes through accurate and real-time data processing',
 'labels': ['finance', 'management', 'technology'],
 'scores': [0.6133806705474854, 0.23070813715457916, 0.1559111475944519]}
```

Analysis on example 2:
Pada example ini, model zero-shot classification mampu mengklasifikasikan teks tanpa perlu pelatihan khusus pada label yang diberikan. Hasil menunjukkan bahwa topik “finance” memiliki skor tertinggi, yang sesuai dengan isi teks yang membahas sistem keuangan. Model juga memberikan alternatif label lain dengan skor lebih rendah sebagai kemungkinan tambahan. Ini menunjukkan fleksibilitas model dalam memahami konteks lintas domain.


---

## Example 3 - Text Generator

```python
# TODO :
generator = pipeline("text-generation", model="gpt2") # or change to gpt-2
generator(
    "This is how I start my day",
    max_length=30, # you can change this
    num_return_sequences=2, # and this too
)

```

Result : 

```python
GPT2LMHeadModel LOAD REPORT from: gpt2
Key                  | Status     |  | 
---------------------+------------+--+-
h.{0...11}.attn.bias | UNEXPECTED |  | 

Notes:
- UNEXPECTED	:can be ignored when loading from different task/architecture; not ok if you expect identical arch.
Setting `pad_token_id` to `eos_token_id`:50256 for open-end generation.
Both `max_new_tokens` (=256) and `max_length`(=30) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
[{'generated_text': "This is how I start my day: I'm going to do a little introspective. This will take about 15 minutes. I'll start with a short introspective. Then, I'll set aside a little bit, then I'll make a little break for a few more minutes. Then I'll start taking a few more pictures and then I'll try out a few more pictures. I'll try to take as many photos as possible, and then I'll go straight to the next picture. That's where things get tricky.\n\nI usually do a lot of photos before the break, but if I get tired or I've been taking too much, then I'll come back to it. Then I'll go back to my usual routine and come back to it in a couple of minutes. I'll take a couple more pictures and then I'll go back to the next one. I'll take more pictures and then I'll go back to it in a couple of minutes. I'll go back to my normal routine and come back to it in a couple of minutes.\n\nOne thing I try to do at the end of each day is to have a lot of pictures of myself, because I don't have time to do it all. I just need to be able to see, or at least"},
 {'generated_text': 'This is how I start my day.\n\n"I\'m going to be standing in front of my TV and talking to people, and it\'s going to be really funny," he says. "I don\'t know what they are going to say, but I hope they\'re still listening."\n\nAdvertisement\n\nIt\'s been 11 years since he first heard of his first comedy. He started writing for a newspaper and was working at a restaurant, but that changed in 2001 when his wife, who had already written his last story, began telling him that his wife had died.\n\n"They were actually trying to figure out what to do with her," he says. "But I wasn\'t sure, and I guess one of the things they tried to do was just do their own thing. They had just gone and worked on it, and they were taking care of her. And it was just a weird feeling. I remember thinking, \'Oh, I\'ve got to get back to writing.\'"\n\nIn 2004, he moved to New York and began working on his next story. In 2005, he finally finished his first story and moved in with his wife and started writing another one. He then started writing a book with a new title, and in 2006, he started writing an article for New'}]
```


## Example 3.5 - Masked Language Modeling

```python
unmasker = pipeline("fill-mask", "distilroberta-base")
unmasker("This is how I <mask> my day", top_k=4)

```
Result : 

```python
RobertaForMaskedLM LOAD REPORT from: distilroberta-base
Key                         | Status     |  | 
----------------------------+------------+--+-
roberta.pooler.dense.bias   | UNEXPECTED |  | 
roberta.pooler.dense.weight | UNEXPECTED |  | 

Notes:
- UNEXPECTED	:can be ignored when loading from different task/architecture; not ok if you expect identical arch.
[{'score': 0.19619743525981903,
  'token': 30412,
  'token_str': ' mathematical',
  'sequence': 'This course will teach you all about mathematical models.'},
 {'score': 0.04052695631980896,
  'token': 38163,
  'token_str': ' computational',
  'sequence': 'This course will teach you all about computational models.'},
 {'score': 0.033017825335264206,
  'token': 27930,
  'token_str': ' predictive',
  'sequence': 'This course will teach you all about predictive models.'},
 {'score': 0.03194141760468483,
  'token': 745,
  'token_str': ' building',
  'sequence': 'This course will teach you all about building models.'}]
```

Analysis on example 3 and 3.5:
Pada text generation, model GPT-2 mampu menghasilkan teks lanjutan yang cukup panjang dan koheren dari prompt awal yang diberikan. Meskipun terkadang terdapat pengulangan atau struktur yang kurang rapi, hasilnya masih terlihat natural seperti tulisan manusia. Sementara itu, pada masked language modeling, model berhasil memprediksi kata yang hilang dengan beberapa kemungkinan yang relevan. Kedua pendekatan ini menunjukkan kemampuan model dalam memahami konteks bahasa secara mendalam.


---

## Example 4 - Name Entity Recognition (NER)

```python
# TODO :
ner = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english", aggregation_strategy="simple")
ner("My name is Kennedi Yeo and I am studying at Batam International University in Batam")
```

Result : 

```python
BertForTokenClassification LOAD REPORT from: dbmdz/bert-large-cased-finetuned-conll03-english
Key                      | Status     |  | 
-------------------------+------------+--+-
bert.pooler.dense.bias   | UNEXPECTED |  | 
bert.pooler.dense.weight | UNEXPECTED |  | 

Notes:
- UNEXPECTED	:can be ignored when loading from different task/architecture; not ok if you expect identical arch.
[{'entity_group': 'PER',
  'score': np.float32(0.99860793),
  'word': 'Kennedi Yeo',
  'start': 11,
  'end': 22},
 {'entity_group': 'ORG',
  'score': np.float32(0.99567443),
  'word': 'Batam International University',
  'start': 44,
  'end': 74},
 {'entity_group': 'LOC',
  'score': np.float32(0.9958049),
  'word': 'Batam',
  'start': 78,
  'end': 83}]
```

Analysis on example 4:
Model Named Entity Recognition (NER) berhasil mengidentifikasi entitas penting seperti nama orang, organisasi, dan lokasi dari teks. Hasilnya menunjukkan bahwa “Kennedi Yeo” dikenali sebagai person, “Batam International University” sebagai organisasi, dan “Batam” sebagai lokasi. Tingkat kepercayaan yang tinggi menunjukkan akurasi model dalam mengenali entitas. Hal ini sangat berguna untuk ekstraksi informasi dari teks secara otomatis.


---

## Example 5 - Question Answering

```python
# TODO :
qa_model = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
question = "What is the main purpose of machine learning in modern applications?"
context = "Machine learning is a branch of artificial intelligence that focuses on building systems capable of learning from data and improving their performance over time without being explicitly programmed, and it is widely used in modern applications such as recommendation systems, fraud detection, and predictive analytics."
qa_model(question = question, context = context)
```

Result : 

```python
{'score': 0.128738135099411,
 'start': 296,
 'end': 316,
 'answer': 'predictive analytics'}
```

Analysis on example 5:
Model question answering mampu menemukan jawaban yang relevan berdasarkan konteks yang diberikan. Meskipun skor kepercayaan tidak terlalu tinggi, jawaban yang dihasilkan tetap sesuai dengan isi teks. Model memilih bagian teks yang paling mendekati maksud pertanyaan. Ini menunjukkan bahwa model dapat memahami hubungan antara pertanyaan dan konteks secara cukup baik.


---

## Example 6 - Text Summarization

```python
# TODO :
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
summarizer(
    """
Learning data science is an exciting journey that requires patience, curiosity, and consistent practice. Many beginners feel overwhelmed when they first encounter concepts such as statistics, programming, and machine learning algorithms. However, by breaking down complex topics into smaller parts, the learning process becomes much more manageable. For example, understanding data visualization tools like Python libraries can help learners see patterns and trends more clearly. In addition, practicing with real-world datasets improves problem-solving skills and builds confidence. It is also important to stay motivated and not be afraid of making mistakes, as they are part of the learning process. With dedication and the right resources, anyone can gradually develop strong data science skills and apply them in various industries.
"""
)
```

Result : 

```python
[{'summary_text': ' Many beginners feel overwhelmed when they first encounter concepts such as statistics, programming, and machine learning algorithms . By breaking down complex topics into smaller parts, the learning process becomes much more manageable . Understanding data visualization tools like Python libraries can help learners see patterns and trends more clearly . Practice with real-world datasets improves problem-solving skills and builds confidence .'}]
```

Analysis on example 6:
Model summarization berhasil merangkum teks panjang menjadi versi yang lebih singkat namun tetap mempertahankan inti informasi. Kalimat-kalimat penting seperti kesulitan belajar dan pentingnya latihan tetap muncul dalam ringkasan. Hal ini menunjukkan kemampuan model dalam mengekstrak informasi utama dari teks kompleks. Model ini sangat berguna untuk efisiensi dalam membaca dokumen panjang.


---

## Example 7 - Translation

```python
# TODO :
translator_id = pipeline("translation", model="Helsinki-NLP/opus-mt-id-fr")
translator_id("Belajar membuat kecerdasan buatan")
```

Result : 

```python
[{'translation_text': "L'apprentissage de l'intelligence artificielle."}]
```

Analysis on example 7:
Model translation mampu menerjemahkan teks dari bahasa Indonesia ke bahasa Prancis dengan cukup akurat. Struktur kalimat hasil terjemahan terlihat natural dan sesuai dengan tata bahasa target. Meskipun sederhana, hasil ini menunjukkan kemampuan model dalam memahami makna lintas bahasa. Model seperti ini sangat berguna dalam aplikasi multilingual.
