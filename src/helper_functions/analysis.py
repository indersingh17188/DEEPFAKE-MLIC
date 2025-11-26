import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import tqdm
import matplotlib

matplotlib.use('Agg')
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as col
import pandas as pd

import seaborn as sns

def collect_feature(data_loader: DataLoader, feature_extractor: nn.Module,
                    device: torch.device, max_num_features=None) -> torch.Tensor:
    """
    Fetch data from `data_loader`, and then use `feature_extractor` to collect features

    Args:
        data_loader (torch.utils.data.DataLoader): Data loader.
        feature_extractor (torch.nn.Module): A feature extractor.
        device (torch.device)
        max_num_features (int): The max number of features to return

    Returns:
        Features in shape (min(len(data_loader), max_num_features * mini-batch size), :math:`|\mathcal{F}|`).
    """
    feature_extractor.eval()
    all_features = []
    with torch.no_grad():
        for i, data in enumerate(tqdm.tqdm(data_loader)):
            if max_num_features is not None and i >= max_num_features:
                break
            inputs = data[0].to(device)
            feature = feature_extractor(inputs).cpu()
            
            all_features.append(feature)
    return torch.cat(all_features, dim=0)

def tsne_visualize(source_feature: torch.Tensor, target_feature: torch.Tensor,
              filename: str, source_color='r', target_color='b'):
    """
    Visualize features from different domains using t-SNE.

    Args:
        source_feature (tensor): features from source domain in shape :math:`(minibatch, F)`
        target_feature (tensor): features from target domain in shape :math:`(minibatch, F)`
        filename (str): the file name to save t-SNE
        source_color (str): the color of the source features. Default: 'r'
        target_color (str): the color of the target features. Default: 'b'

    """
    source_feature = source_feature.numpy()
    target_feature = target_feature.numpy()
    features = np.concatenate([source_feature, target_feature], axis=0)

    # map features to 2-d using TSNE
    X_tsne = TSNE(n_components=2, random_state=33).fit_transform(features)

    # domain labels, 1 represents source while 0 represents target
    domains = np.concatenate((np.ones(len(source_feature)), np.zeros(len(target_feature))))

    # visualize using matplotlib
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=domains, cmap=col.ListedColormap([target_color, source_color]), s=20)
    plt.xticks([])
    plt.yticks([])
    plt.savefig(filename)

def tsne_visualize_single(features: torch.Tensor, filename: str, 
                          color='r'):

    features = features.numpy()

    # map features to 2-d using TSNE
    X_tsne = TSNE(n_components=2, random_state=33, init='pca').fit_transform(features)

    # visualize using matplotlib
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    plt.scatter(X_tsne[:, 0], X_tsne[:, 1], s=20)
    plt.xticks([])
    plt.yticks([])
    plt.savefig(filename)
    
def tsne_visualize_single_label(features_with_labels: torch.Tensor, filename: str, 
                          classes):
    classes.append('original')
    features_with_labels = features_with_labels.numpy()
    
    ### creating a dataframe of all the features with their respective labels
    # feature_names (f1 to f2048)
    feat_cols = ['f' + str(x+1) for x in range(features_with_labels.shape[1]-1)]
    # dataframe from features
    df = pd.DataFrame(features_with_labels[:,:-1], columns=feat_cols)
    df['label'] = features_with_labels[:,-1] # adding labels in the dataframe
    
    # replacing labels idx to label names in the dataframe
    for i in range(len(df)):
        label_id = df['label'].loc[i]
        df['label'].loc[i] = classes[int(label_id)]
    
    # map features_with_labels to 2-d using TSNE
    X_tsne = TSNE(n_components=2, random_state=33, init='pca').fit_transform(features_with_labels[:,:-1])
    df['tsne_1'] = X_tsne[:,0]
    df['tsne_2'] = X_tsne[:,1]    
    
    import pdb; pdb.set_trace()
    # !import code; code.interact(local=vars())
    sns.scatterplot(x='tsne_1', y='tsne_2',hue='label',palette="deep",data=df,alpha=0.6,style='label')
    plt.savefig('1.png')
    plt.savefig(filename)
    
def collect_label_wise_features(data_loader: DataLoader, feature_extractor: nn.Module,
                    device: torch.device, labels=None, max_num_features=None) -> torch.Tensor:
  
    feature_extractor.eval()
    my_dict = {}
    if labels is None:
        labels = ['label' + str(i) for i in range(6)]
    
    with torch.no_grad():
        for i, (imgs, target) in enumerate(tqdm.tqdm(data_loader)):
            if max_num_features is not None and i >= max_num_features:
                break
            if not len(target) == 1:
                assert "Give a batch size of 1"
            inputs = imgs.to(device)
            features = feature_extractor(inputs).cpu()
            target = target.numpy()
            
            cat_idxs = np.where(target==1)[1]			
            for j in range(len(cat_idxs)):
                update_dict(my_dict, labels[cat_idxs[j]], features)    
            
    return my_dict

def update_dict(dict, key, features):
    if key not in dict:
        dict[key] = []
    dict[key].append(features.squeeze().numpy())

def collect_feature_single_label(data_loader: DataLoader, feature_extractor: nn.Module,
                    device: torch.device, max_num_features=None) -> torch.Tensor:
    """
    Fetch data from `data_loader`, and then use `feature_extractor` to collect features

    Args:
        data_loader (torch.utils.data.DataLoader): Data loader.
        feature_extractor (torch.nn.Module): A feature extractor.
        device (torch.device)
        max_num_features (int): The max number of features to return

    Returns:
        Features in shape (min(len(data_loader), max_num_features * mini-batch size), :math:`|\mathcal{F}|`).
    """
    feature_extractor.eval()
    all_features = []
    with torch.no_grad():
        for i, data in enumerate(tqdm.tqdm(data_loader)):
            if max_num_features is not None and i >= max_num_features:
                break
            idx = ((data[1].detach()==1).nonzero(as_tuple=True)[1])
            
            if len(idx) == 1:      # single-label samples     
                # import pdb; pdb.set_trace()  
                inputs = data[0].to(device)
                feature = feature_extractor(inputs).cpu() 
                feature_with_label = torch.cat((feature.squeeze(),idx))     
                all_features.append(feature_with_label.unsqueeze(0))
                
            elif len(idx) == 0:  # not fake (original) samples
                inputs = data[0].to(device)
                feature = feature_extractor(inputs).cpu() 
                idx = torch.tensor([5.])
                feature_with_label = torch.cat((feature.squeeze(),idx))          
                all_features.append(feature_with_label.unsqueeze(0))
                
            else: # all multi-label samples
                continue
    return torch.cat(all_features, dim=0)

def collect_feature_multi_label(data_loader: DataLoader, feature_extractor: nn.Module,
                    device: torch.device, max_num_features=None) -> torch.Tensor:
    """
    Fetch data from `data_loader`, and then use `feature_extractor` to collect features

    Args:
        data_loader (torch.utils.data.DataLoader): Data loader.
        feature_extractor (torch.nn.Module): A feature extractor.
        device (torch.device)
        max_num_features (int): The max number of features to return

    Returns:
        Features in shape (min(len(data_loader), max_num_features * mini-batch size), :math:`|\mathcal{F}|`).
    """
    feature_extractor.eval()
    all_features = []
    with torch.no_grad():
        for i, data in enumerate(tqdm.tqdm(data_loader)):
            if max_num_features is not None and i >= max_num_features:
                break
            idx = ((data[1].detach()==1).nonzero(as_tuple=True)[1])
            
            if not len(idx) == 0:     
                # import pdb; pdb.set_trace()                  
                inputs = data[0].to(device)
                feature = feature_extractor(inputs).cpu()
                for j in range(len(idx)):
                    # import pdb; pdb.set_trace()              
 
                    feature_with_label = torch.cat((feature.squeeze(),idx[j].unsqueeze(0)))     
                    all_features.append(feature_with_label.unsqueeze(0))
            else: #original image
                
                inputs = data[0].to(device)
                feature = feature_extractor(inputs).cpu() 
                idx = torch.tensor([5.])
                feature_with_label = torch.cat((feature.squeeze(),idx))          
                all_features.append(feature_with_label.unsqueeze(0))

    return torch.cat(all_features, dim=0)
