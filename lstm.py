# -*- coding: utf-8 -*-
"""
problem tanımı : lstm ile metin türetme
"""

import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter
from itertools import product

#veri yükleme ve ön işleme
text ="""Bu ürün beklentilerimi fazlasıyla karşıladı. 
Malzeme kalitesi oldukça iyi ve dayanıklı görünüyor. 
Kullanımı son derece pratik ve rahat. 
Paketleme özenliydi, kargo da hızlı geldi.
Genel olarak memnun kaldım ve kesinlikle tavsiye ederim."""
 
#veri ön işleme
words = text.replace(".", "").replace("!", "").lower().split()
 
#kelime frekanslarını hesapla ve indeksleme oluştur
word_counts = Counter(words)
vocab = sorted(word_counts, key=word_counts.get, reverse=True)

word_to_ix = {word: i for i, word in enumerate(vocab)}
ix_to_word = {i: word for i, word in enumerate(vocab)}

#eğitim verisi hazırlama
data = [(words[i], words[i+1]) for i in range(len(words)-1)]

#lstm modelini tanımlama
class LSTM(nn.Module):
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super(LSTM, self).__init__() 
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        
    def forward(self, x):
        """
           input -> embedding -> lstm -> fc -> output
        """
        x = self.embedding(x)
        lstm_out, _ = self.lstm(x.view(1, 1, -1))
        output = self.fc(lstm_out.view(1, -1))
        return output  

#hyperparameter tuning
def prepare_squence(seq, to_ix):
    return torch.tensor([to_ix[w] for w in seq], dtype=torch.long)
    
# hyperparameter tuning kombinasyonlarını belirle
embedding_sizes = [8, 16]  # DÜZELTME: _sizes eklendi
hidden_sizes = [32, 64]     # DÜZELTME: _sizes eklendi
learning_rates = [0.01, 0.005]

best_loss = float("inf")
best_params = {}

print("Hyperparameter tuning başlıyor...")

#grid search
for emb_size, hid_size, lr in product(embedding_sizes, hidden_sizes, learning_rates):
    # DÜZELTME: hidden_size -> hid_size (değişken isim çakışması çözüldü)
    
    print(f"\nDenenen: emb={emb_size}, hidden={hid_size}, lr={lr}")
    
    #modeli tanımla
    model = LSTM(len(vocab), emb_size, hid_size)  # DÜZELTME
    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    epochs = 50
    total_loss = 0
    for epoch in range(epochs):
        epoch_loss = 0
        for word, next_word in data:
            model.zero_grad()
            input_tensor = prepare_squence([word], word_to_ix)
            target_tensor = prepare_squence([next_word], word_to_ix)
            output = model(input_tensor)
            loss = loss_function(output, target_tensor)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if epoch % 10 == 0:
            print(f"Epoch: {epoch}, Loss: {epoch_loss:.5f}")
        total_loss = epoch_loss
        
    #en iyi modeli kaydet
    if total_loss < best_loss:
        best_loss = total_loss
        best_params = {"embedding_dim": emb_size, "hidden_dim": hid_size, "learning_rate": lr}
    print()

print(f"\n{'='*50}")
print(f"Best params: {best_params}")
print(f"Best loss: {best_loss:.5f}")
print('='*50)

#lstm training - final model
# DÜZELTME: hidden_dim parametresi doğru kullanıldı
final_model = LSTM(
    len(vocab), 
    best_params['embedding_dim'], 
    best_params['hidden_dim']  # DÜZELTME: embedding_dim -> hidden_dim
)
optimizer = optim.Adam(final_model.parameters(), lr=best_params['learning_rate'])
loss_function = nn.CrossEntropyLoss()

print("\nFinal model training başlıyor...")
epochs = 100
for epoch in range(epochs):
    epoch_loss = 0
    for word, next_word in data:  # DÜZELTME: nest_word -> next_word
        final_model.zero_grad()
        input_tensor = prepare_squence([word], word_to_ix)
        target_tensor = prepare_squence([next_word], word_to_ix)
        output = final_model(input_tensor)
        loss = loss_function(output, target_tensor)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    if epoch % 10 == 0:
        print(f"Final model epoch: {epoch}, Loss: {epoch_loss:.5f}")

# test ve doğrulama
def predict_sequence(start_word, num_words):
    current_word = start_word
    output_sequence = [current_word]
    
    for _ in range(num_words):
        with torch.no_grad():
            input_tensor = prepare_squence([current_word], word_to_ix)
            output = final_model(input_tensor)
            predicted_idx = torch.argmax(output).item()
            predicted_word = ix_to_word[predicted_idx]
            output_sequence.append(predicted_word)
            current_word = predicted_word
    return output_sequence      

print("\n" + "="*50)
print("METIN ÜRETME TESTİ")
print("="*50)

start_word = "ve"
num_prediction = 5
predicted_sequence = predict_sequence(start_word, num_prediction)
print(f"\nBaşlangıç kelimesi: '{start_word}'")
print(f"Üretilen metin: {' '.join(predicted_sequence)}")