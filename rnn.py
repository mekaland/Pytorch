# -*- coding: utf-8 -*-
"""
rnn: tekrarlayan sinir ağları: zaman serilerinde kullanılıyordu : kısa özet
veri seti seçme
"""
#veriyi oluştur ve görselleştir
import torch
import torch.nn as nn
import numpy as np 
import matplotlib.pyplot as plt

def generate_data(seq_length=50, num_samples=1000):
    X = np.linspace(0, 100, num_samples)
    y = np.sin(X)
    sequences = []
    targets = []
    
    for i in range(len(X) - seq_length):
        sequences.append(y[i:i+seq_length])
        targets.append(y[i+seq_length])
    
    return X, y, np.array(sequences), np.array(targets)

# Fonksiyondan 4 değer alıyoruz
X_plot, y_plot, sequences, targets = generate_data()

plt.figure(figsize=(8, 4))
plt.plot(X_plot, y_plot, label='sin(t)', color='b', linewidth=2)
plt.title("Sinüs Dalga Grafiği")
plt.xlabel("Zaman (radyan)")
plt.ylabel("Genlik")
plt.legend()
plt.grid(True)
plt.show()

#rnn modelini oluştur
class RNN(nn.Module):
    
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super(RNN, self).__init__()
        #input_size: giriş boyutu
        #hidden_size: hidden layerda bulunacak olan hücrelerin sayısı
        #num_layers: rnn in kaç katmanlı olacağı
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size) #fully connected layer output
    
    def forward(self, x):
        out, _ = self.rnn(x) # rnn'e girdiyi ver çıktıyı al
        out = self.fc(out[:, -1, :]) # son zaman adımındaki çıktıyı al ve fc layer'a bağla
        return out

# RNN training
seq_length = 50 # input dizisinin boyutu
input_size = 1
hidden_size = 16 # gizli katmandaki düğüm sayısı
output_size = 1 # output boyutu
num_layers = 1 # rnn katman sayısı
epochs = 20 # modelin kaç kez tüm veri seti üzerinde eğitileceği
batch_size = 32 # her bir eğitim adımında kaç örneğin kullanılacağı
learning_rate = 0.001 # optimizasyon algoritması için öğrenme oranı

# veriyi hazırla 
X_plot, y_plot, X, y = generate_data(seq_length)
X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

dataset = torch.utils.data.TensorDataset(X, y) # veri seti oluşturma
dataLoader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

# modeli tanımla
model = RNN(input_size, hidden_size, output_size, num_layers)
criterion = nn.MSELoss() 
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# modelimizin eğitim döngüsünü tanımlıyoruz
for epoch in range(epochs):
    for batch_x, batch_y in dataLoader:
        optimizer.zero_grad()
        pred_y = model(batch_x)
        loss = criterion(pred_y, batch_y)
        loss.backward()
        optimizer.step() # ağırlıkları güncelle
    print(f"Epoch: {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

print("\nModel eğitimi tamamlandı!")

# rnn test and evaluation
X_test = np.linspace(100, 110, seq_length).reshape(1,-1) #ilk test verisi
y_test = np.sin(X_test) # test verimizin gerçek değeri

X_test2 = np.linspace(120,130,seq_length).reshape(1,-1)
y_test2 = np.sin(X_test2)

#from numpy to tensor
X_test = torch.tensor(y_test,dtype=torch.float32).unsqueeze(-1)
X_test2 = torch.tensor(y_test2,dtype=torch.float32).unsqueeze(-1)

#modelimizi kullanarak prediction yap
model.eval()
prediction1= model(X_test).detach().numpy()#ilk test verisi için tahmin
prediction2= model(X_test2).detach().numpy()

#sonucları görselleştir
plt.figure()
plt.plot(np.linspace(0,100,len(y)), y ,marker ="o", label="Training dataset")
plt.plot(X_test.numpy().flatten(), marker="o", label="Test 1")
plt.plot(X_test2.numpy().flatten(),marker="o",label = "Test 2")
plt.plot(np.arrange(seq_length, seq_length+1), prediction1.flatten(), "ro", label = "Prediction 1")
plt.plot(np.arrange(seq_length, seq_length+1), prediction2.flatten(), "ro", label = "Prediction 2")
plt.legend()
plt.show()












