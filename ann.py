# -*- coding: utf-8 -*-
"""
Problen Tanımı: mnist veri seti ile rakam sınıflandırma projesi
MNIST
ANN: Yapay Sinir Ağları
"""
#library
import torch #pytorch kutuphanesi 
import torch.nn as nn # yapay sinir ağları katmanlarını tanımlamak için kullan
import torch.optim as optim #optimiasyon algoritmalarını içeren modül
import torchvision # gorüntü işleme ve pretraineed modellerini içerir
import torchvision.transforms as transforms # gorüntü donusumleri yapmak
import matplotlib.pyplot as plt

#optinal
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import os
print("Çalışma dizini:", os.getcwd())

# Çalışma dizinini 1_ann klasörüne değiştir
os.chdir(r"C:\Users\kadir\Desktop\pytorch\1_ann")
print("Yeni çalışma dizini:", os.getcwd())
#veri seti yükleme
def get_data_loaders(batch_size=64): # her iterasyonda işlenecek veri sayısı

    transform = transforms.Compose([
        transforms.ToTensor(), #gorüntüyü tensore çevirir ve 0-255 _> 0-1 ölçeklendirir
        transforms.Normalize((0.5,), (0.5,)) #piksel değerlerini -1 ile 1 arasına ölçeklendiri
        
    ])        
    
    #mnist veri setini inddir ve eğitim test kümelerini oluştur
    train_set = torchvision.datasets.MNIST(root="./data", train = True , download= True, transform=transform)
    test_set = torchvision.datasets.MNIST(root="./data", train = False , download= True, transform=transform)
    
    #pytorch veri yükleyicisini oluştur
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size,shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size= batch_size, shuffle=False)
    
    return train_loader, test_loader
#train_loader, test_loader = get_data_loaders()


#data visualization
def visualize_samples(loader,n):
    images,labels = next(iter(loader)) #ilk batchten goruntu ve etikleri alalım
    fig , axes = plt.subplots(1,n,figsize=(10,5)) # n farklı gortuntu için görselleştirme alanı
    for i in range(n):
        axes[i].imshow(images[i].squeeze(), cmap = "gray") #görseli gri tonlamalı göster
        axes[i].set_title(f"Label: {labels[i].item()}") #goruntuye ait sınıf etiketini baslık
        axes[i].axis("off") #eksenleri gizle
    plt.show()
    
#visualize_samples(train_loader,4)
#define ann

#yapay sinir ağı class
class NeuralNetwork(nn.Module): #pytorchun nn.module sınıfından miras alıyor
   
      def __init__(self): ## nn insa etmek için gerekli olan bilesenleri tanımla
          super(NeuralNetwork, self).__init__()
          
          
          self.flatten = nn.Flatten()  # elimizde bulunan görüntüleri 2d vektor haline (1D) çevirelim -> 28*28=784
          self.fc1 = nn.Linear(28*28, 128) # inpıt size = 784 output size=128
          self.relu = nn.ReLU()
          self.fc2 = nn.Linear(128, 64) #128 = input , 64 = outpur
          self.fc3 = nn.Linear(64,10) #64 input 10 output 10 sınıflı bir sınıflandırma o yüzden 10
          
          #ilk tam bağlı katmanı oluştur
          #aktivasyon fonksiyonu oluştur
          #ikinci tam bağlı katmanı oluştur
          #çıktı katmanı oluştur
          
      
      def forward(self, x):  # giris olarak x =goruntu alsin
         # inital x = 28*28 lik bir goruntu 
         x = self.flatten(x)  # 784luk hale getir
         x = self.fc1(x)      # 1. bagli katman
         x = self.relu(x)
         x = self.fc2(x)      # 2. bagli katman
         x = self.relu(x)
         x = self.fc3(x)      # 3. bagli katman
    
         return x  # modelimin ciktisini return edelim
          
# create model and compile 
#model=NeuralNetwork().to(device)

#kayıp fonk ve optimizasyon algoritmasını belirle
define_loss_and_optimizer = lambda model: (
    nn.CrossEntropyLoss(), #multi class classification loss func
    optim.Adam(model.parameters(), lr= 0.001) # update weights with adam
)
#criterion, optimizer = define_loss_and_optimizer(model)
#train
def train_model(model, train_loader, criterion, optimizer, epochs = 10 ):
    
    #modelimizi eğitim moduna alalım
    model.train()
    #her bir epoch sonucunda elde edilen loss değerlerini saklamak için liste
    train_losses = []
    #belirtilen epoch sayısı kadar eğitim yapalım
    for epoch in range(epochs):
        total_loss = 0
     # tüm eğitim verileri üzerinde iterasyon gerçekleştir
        for images, labels in train_loader:
            images, labels = images.to(device),labels.to(device) #verileri cihaza tası
            
     #gradyanları (türeve dayalı hata yayılım değerleri ) sıfırla
            optimizer.zero_grad()
     #modeli uygula, forward  f
            predictions = model(images)
     #loss hesaplama 
            loss = criterion(predictions, labels)
     #geri yayılım yani gradyan hesaplama
            loss.backward()
     #ağırlıkları güncelleme 
            optimizer.step()
        
            total_loss = total_loss + loss.item()
    
        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.3f}")
      #loss graph
    plt.figure()
    plt.plot(range(1, epochs+1),train_losses, marker="o",linestyle ="-", label= "Train loss" )
    plt.xlabel("Epochs")
    plt.ylabel("loss")
    plt.title("Training Loss")
    plt.legend()
    plt.show()

#train_model(model, train_loader, criterion, optimizer, epochs=5)
#test
def test_model(model, test_laoder):
    model.eval() #modelimizi değerlendirme moduna al
    correct = 0 #doğru tahmin sayacı
    total = 0 #toplam veri sayacı
    
    with torch.no_grad(): #gradyan hesaplama gereksiz olduğundan kapattık
         for images, labels in test_loader:
             images, labels = images.to(device), labels.to(device)
             predictions = model(images)
             _, predicted = torch.max(predictions,1) #en yüksek olasılıklı sınıfın etiketini bul
             total += labels.size(0) #toplam veri sayısını güncelle
             correct += (predicted == labels).sum().item() #doğru say
    print(f"Test accuracy: {100*correct/total:.3f}% ")
    
#test_model(model, test_loader)


# main
if __name__ == "__main__":
    train_loader, test_loader =get_data_loaders()
    visualize_samples(train_loader, 5)
    model=NeuralNetwork().to(device)
    criterion, optimizer = define_loss_and_optimizer(model)
    train_model(model, train_loader, criterion, optimizer)
    test_model(model,test_loader)
