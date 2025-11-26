import pathlib
import torch
from torch.nn import functional as F
import torch.utils.data as data
import pdb
import pandas as pd
from PIL import Image

class deepfake_5(data.Dataset):
    def __init__(self, data_dir, split, classes, transform=None):
        self.data_dir = data_dir    
        self.transform = transform
        self.classes = classes
        self.num_classes = len(self.classes)
        
        self.data = pd.read_csv(pathlib.Path(data_dir, 'annotations', split + '.csv'))
        self.data.label = self.data.label.apply(lambda x: x[1:-1].split(',')) # removing '' from labels
        print('----> Loaded {} samples for {} set'.format(len(self.data), split))
        
        
    def __len__(self):
        return len(self.data)
    
    def get_label(self, index):
        label_data = self.data.label[index]
        label_data = torch.Tensor([int(x) for x in label_data]).to(torch.int64)
        if label_data.sum()==0: # if no manipulation
            label = torch.zeros(self.num_classes).float() # label for original image (all 0s)
        else:
            label = F.one_hot(label_data, num_classes=len(self.classes)+1).sum(axis=0)[1:].float()
        return label
    
    def __getitem__(self, index):
        p = pathlib.Path(self.data.file_path[index])
        img_path = pathlib.Path(self.data_dir, *p.parts[1:])
        img = Image.open(img_path)
        if self. transform is not None:
            img = self.transform(img)
        label = self.get_label(index)
        return img, label
  
  
class deepfake(data.Dataset):
    def __init__(self, data_dir, split, classes, transform=None):
        self.data_dir = data_dir    
        self.transform = transform
        self.classes = classes
        self.num_classes = len(self.classes)
        
        self.data = pd.read_csv(pathlib.Path(data_dir, 'annotations', split + '.csv'))
        self.data.label = self.data.label.apply(lambda x: x[1:-1].split(',')) # removing '' from labels
        print('----> Loaded {} samples for {} set'.format(len(self.data), split))
        
    def __len__(self):
        return len(self.data)
    
    def get_label(self, index):
        label_data = self.data.label[index]
        label_data = torch.Tensor([int(x) for x in label_data]).to(torch.int64)
        
        if label_data.sum()==0: # if no manipulation
            label = torch.Tensor([1., 0., 0., 0., 0., 0.]) # label for original image
        else:
            label = F.one_hot(label_data, num_classes=self.num_classes).sum(axis=0).float()
            label[0] = 0. # 
        return label
    
    def __getitem__(self, index):
        p = pathlib.Path(self.data.file_path[index])
        img_path = pathlib.Path(self.data_dir, *p.parts[1:])
        img = Image.open(img_path)
        if self. transform is not None:
            img = self.transform(img)
        label = self.get_label(index)
        return img, label  


class deepfake_binary(data.Dataset):
    def __init__(self, data_dir, split, transform=None):
        self.data_dir = data_dir    
        self.transform = transform
        self.classes = ['orignal', 'fake']
        self.num_classes = len(self.classes)
        
        self.data = pd.read_csv(pathlib.Path(data_dir, 'annotations', split + '.csv'))
        self.data.label = self.data.label.apply(lambda x: x[1:-1].split(',')) # removing '' from labels
        print('----> Loaded {} samples for {} set'.format(len(self.data), split))
        
    def __len__(self):
        return len(self.data)
    
    def get_label(self, index):
        label_data = self.data.label[index]
        label_data = torch.Tensor([int(x) for x in label_data]).to(torch.int64)
        if label_data.sum()==0: # if original
            label = torch.Tensor([1.,0.]).long() # label for original image (all 0s)
        else:
            label = torch.Tensor([0.,1.]).long() # label for fake image
        return label
    
    def __getitem__(self, index):
        p = pathlib.Path(self.data.file_path[index])
        img_path = pathlib.Path(self.data_dir, *p.parts[1:])
        img = Image.open(img_path)
        if self. transform is not None:
            img = self.transform(img)
        label = self.get_label(index)
        return img, label
  
   
class facial_components(deepfake_5):
    def __init__(self, data_dir, split, transform=None):
        print('\n----Loading data for Facial component manipulation----->')
        # classes = ['original', 'nose', 'eye', 'eyebrow', 'lip', 'hair']  
        classes = ['nose', 'eye', 'eyebrow', 'lip', 'hair']        
              
        super().__init__(data_dir, split, classes, transform)
        
class facial_attributes(deepfake_5):
    def __init__(self, data_dir, split, transform=None):
        print('\n---->Loading data for Facial attributes manipulation----->')        
        # classes = ['original', 'Bangs', 'Eyeglasses', 'Beard', 'Smiling', 'Young']    
        classes = ['Bangs', 'Eyeglasses', 'Beard', 'Smiling', 'Young']        
            
        super().__init__(data_dir, split, classes, transform)
        
    
        