# -*- coding: utf-8 -*-
"""
problem tanımı: CIFAR10 veriseti sınıflandırma problemi
CNN
"""

#import library
import torch 
import torch.nn as nn #sinir ağı katmanları için
import torch.optim as optim #optimizasyon algosu için
import torchvision #goruntu işleme için
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#load dataset
def get_data_loaders(batch_size=64): # her iterasyonda işlenecek veri sayısı
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(((0.5,0.5,0.5)), ((0.5,0.5,0.5))) #rgb kanallarını normalize et
        ])
    
    #CIFAR10 verisetini indir ve eğitim test setini oluştur
    train_set = torchvision.datasets.CIFAR10(root="./data",train=True,download=True,transform=transform)
    test_set = torchvision.datasets.CIFAR10(root="./data",train=False,download=True,transform=transform)

    #dataloader
    train_loader = torch.utils.data.DataLoader(train_set,batch_size=batch_size,shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set,batch_size=batch_size,shuffle=False)
    
    return train_loader,test_loader 

#visualize dataset

def imshow(img):
    # verileri normalize etmeden önce geri dönüştür
    img = img/2 + 0.5 #normalize işleminin tersi
    np_img = img.numpy() #tensorden numpy arraye donustur
    plt.imshow(np.transpose(np_img,(1,2,0))) # üç kanal için renkleri doğru sekilde gösterme
    
    
#veri kümesinden örnek görselleri almak için fonk tanımlayalım
def get_sample_images(train_loader):
    data_iter = iter(train_loader)
    images,labels =next(data_iter)
    return images,labels

def visualize(n):
    train_loader, test_loader = get_data_loaders()
    
    # n tane veri görsellestirme
    images,labels = get_sample_images(train_loader)
    plt.figure()
    for i in range(n):
        plt.subplot(1,n, i+1)
        imshow(images[i]) #görseli görselleştir
        plt.title(f"Label:{labels[i].item()}")
        plt.axis("off")     
    plt.show()
    
#visualize(3)

#buil cnn model

class CNN(nn.Module):
    
    def __init__(self):
        
        super(CNN, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1 ) # in_chanel= rgb 3 , out_chanel filtre sayısı, kernel size 3*3
        self.relu = nn.ReLU() #hızlı çalıştığı iöin genelde relu kullanıyoruz
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) #2x2 boyutunce pooling katmanı
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3,padding=1) #64 filtreli 2. katmanımız
        self.dropout = nn.Dropout(0.2) #dropout %20 oranında çalışır
        self.fc1 = nn.Linear(64*8*8,128) #fully connected in 4096 out 128
        self.fc2 = nn.Linear(128, 10) #output layer
         
    
    def forward(self,x):
        """
        image(3*32*32) -> conv (32) -> relu(32) -> pool (16)
        conv (16) -> relu(16) -> pool(8) -> image = 8*8
        flatten
        fc1->relu -> dropout
        fc2-> output

        """
        x=self.pool(self.relu(self.conv1(x)))
        x=self.pool(self.relu(self.conv2(x)))
        x=x.view(-1,64*8*8) #düzleştirme
        x=self.dropout(self.relu(self.fc1(x)))
        x=self.fc2(x)
        return x


#model = CNN().to(device)

# define loss function and optimizer
define_loss_and_optimizer = lambda model: (
    nn.CrossEntropyLoss(),
    optim.SGD(model.parameters(),lr=0.001,momentum= 0.9) 
    )

#training

def train_model(model, train_loader, criterion, optimizer, epochs=5):
    
    #modeli eğitim moduna alalım
    model.train()
    #loss değerlerini sakalamak için bir liste oluştur
    train_losses = []
    #for döngüsü oluştur belirtilen epoch sayısı kadar
    for epoch in range(epochs):
       # toplam loss değerini saklamak için total_loss
       total_loss= 0
       #tüm eğitim veri setini taramak için for döngüsü
       for images, labels in train_loader:
           images, labels = images.to(device), labels.to(device)
           #gradyanları sıfırlamak
           optimizer.zero_grad()
           #forward pro prediction
           outputs = model(images)
           #loss değeri hesapla
           loss = criterion(outputs, labels)
           #geri yayılım yapıcaz
           loss.backward()
           #ağırlıkları güncelleme
           optimizer.step()
           total_loss += loss.item()
           
       avg_loss = total_loss / len(train_loader)
       train_losses.append(avg_loss)
       print(f"Epoch: {epoch+1}/{epochs}, Loss: {avg_loss:.5f}") 
        
#kayıp loss grafiği
    plt.figure()
    plt.plot(range(1, epochs+1),train_losses, marker="o", linestyle="-", label="Train loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training loss ")
    plt.legend()
    plt.show()
      
#train_loader, test_loader = get_data_loaders()
#model = CNN().to(device)
#criterion, optimizer = define_loss_and_optimizer(model)
#train_model(model, train_loader, criterion, optimizer, epochs=10)
         
   

#test
def test_model(model, test_loader,dataset_type):
    model.eval()
    correct=0
    total=0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            _,predicted = torch.max(outputs,1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f"{dataset_type} accuracy: {100 * correct / total} %")

#test_model(model, test_loader, dataset_type="test")
#test_model(model, test_loader, dataset_type="training")

#main program

if __name__ == "__main__":
    
    train_loader, test_loader = get_data_loaders()
    visualize(10)
    model = CNN().to(device)
    criterion, optimizer = define_loss_and_optimizer(model)
    train_model(model, train_loader,criterion, optimizer,epochs=10)
    test_model(model, test_loader, dataset_type="test")
    test_model(model, test_loader, dataset_type="training")






