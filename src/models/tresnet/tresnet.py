import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from src.models.tresnet.layers.anti_aliasing import AntiAliasDownsampleLayer
from .layers.avg_pool import FastAvgPool2d
from .layers.general_layers import SEModule, SpaceToDepthModule
from inplace_abn import InPlaceABN
from torch.nn import Parameter
from src.helper_functions.util import *
import numpy as np
import pickle
from sklearn.metrics import pairwise_distances

import torchvision.models as models



class bottleneck_head(nn.Module):
    def __init__(self, num_features, num_classes, bottleneck_features=200):
        super(bottleneck_head, self).__init__()
        self.embedding_generator = nn.ModuleList()
        self.embedding_generator.append(nn.Linear(num_features, bottleneck_features))
        self.embedding_generator = nn.Sequential(*self.embedding_generator)
        self.FC = nn.Linear(bottleneck_features, num_classes)

    def forward(self, x):
        self.embedding = self.embedding_generator(x)
        logits = self.FC(self.embedding)
        return logits


def conv2d(ni, nf, stride):
    return nn.Sequential(
        nn.Conv2d(ni, nf, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(nf),
        nn.ReLU(inplace=True)
    )


def conv2d_ABN(ni, nf, stride, activation="leaky_relu", kernel_size=3, activation_param=1e-2, groups=1):
    return nn.Sequential(
        nn.Conv2d(ni, nf, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, groups=groups,
                  bias=False),
        InPlaceABN(num_features=nf, activation=activation, activation_param=activation_param)
    )


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, use_se=True, anti_alias_layer=None, change=False):
        super(BasicBlock, self).__init__()
        if stride == 1:
            self.conv1 = conv2d_ABN(inplanes, planes, stride=1, activation_param=1e-3)
        else:
            if anti_alias_layer is None:
                self.conv1 = conv2d_ABN(inplanes, planes, stride=2, activation_param=1e-3)
            else:
                self.conv1 = nn.Sequential(conv2d_ABN(inplanes, planes, stride=1, activation_param=1e-3),
                                           anti_alias_layer(channels=planes, filt_size=3, stride=2))

        self.conv2 = conv2d_ABN(planes, planes, stride=1, activation="identity")
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        reduce_layer_planes = max(planes * self.expansion // 4, 64)
        self.se = SEModule(planes * self.expansion, reduce_layer_planes) if use_se else None

    def forward(self, x):
        if self.downsample is not None:
            residual = self.downsample(x)
        else:
            residual = x

        out = self.conv1(x)
        out = self.conv2(out)

        if self.se is not None: out = self.se(out)

        out += residual

        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, use_se=True, anti_alias_layer=None, change=False):
        super(Bottleneck, self).__init__()
        
        
        self.conv1 = conv2d_ABN(inplanes, planes, kernel_size=1, stride=1, activation="leaky_relu",
                              activation_param=1e-3)
        
        if stride == 1:
            self.conv2 = conv2d_ABN(planes, planes, kernel_size=3, stride=1, activation="leaky_relu",
                                    activation_param=1e-3)
        else:
            if anti_alias_layer is None:
                self.conv2 = conv2d_ABN(planes, planes, kernel_size=3, stride=2, activation="leaky_relu",
                                        activation_param=1e-3)
            else:
                self.conv2 = nn.Sequential(conv2d_ABN(planes, planes, kernel_size=3, stride=1,
                                                      activation="leaky_relu", activation_param=1e-3),
                                           anti_alias_layer(channels=planes, filt_size=3, stride=2))
        if not change:
          self.conv3 = conv2d_ABN(planes, planes * self.expansion, kernel_size=1, stride=1,
                                activation="identity")
        else:
          self.conv3 = conv2d_ABN(planes, 2400, kernel_size=1, stride=1,
                                activation="identity")

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

        reduce_layer_planes = max(planes * self.expansion // 8, 64)
        self.se = SEModule(planes, reduce_layer_planes) if use_se else None

    def forward(self, x):      
        if self.downsample is not None:
            residual = self.downsample(x)
            # print('residual downsampled: ', residual.shape)
        else:
            residual = x
            # print('residual as it is: ', residual.shape)
        
        out = self.conv1(x)
        out = self.conv2(out)
        if self.se is not None: out = self.se(out)

        out = self.conv3(out)
        # print('Conv3 out: ', out.shape)
        out = out + residual  # no inplace
        out = self.relu(out)

        return out


class AGCN(nn.Module):
    # https://github.com/psh150204/GAT/blob/master/layer.py
    # single head attention
    def __init__(self, in_features, out_features, alpha, bias=False):
        super(AGCN, self).__init__()
        print('AGCN block with A+B+C')
        self.alpha = alpha

        self.W = nn.Linear(in_features, out_features, bias = bias)
        self.a_T = nn.Linear(2 * out_features, 1, bias = bias)
        # self.bn = torch.nn.BatchNorm1d(out_features)

        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_T.weight)

        if bias:
            nn.init.constant_(self.W.bias, 0)
            nn.init.constant_(self.a_T.bias, 0)      

    def forward(self, h, adj):
        # h : a tensor with size [N, F] where N be a number of nodes and F be a number of features
        N = h.size(0)
        Wh = self.W(h) # h -> Wh : [N, F] -> [N, F']
        
        # H1 : [N, N, F'], H2 : [N, N, F'], attn_input = [N, N, 2F']

        # H1 = [[h1 h1 ... h1]   |  H2 = [[h1 h2 ... hN]   |   attn_input = [[h1||h1 h1||h2 ... h1||hN]
        #       [h2 h2 ... h2]   |        [h1 h2 ... hN]   |                 [h2||h1 h2||h2 ... h2||hN]
        #            ...         |             ...         |                         ...
        #       [hN hN ... hN]]  |        [h1 h2 ... hN]]  |                 [hN||h1 hN||h2 ... hN||hN]]
        
        H1 = Wh.unsqueeze(1).repeat(1,N,1)
        H2 = Wh.unsqueeze(0).repeat(N,1,1)
        attn_input = torch.cat([H1, H2], dim = -1)

        e = F.leaky_relu(self.a_T(attn_input).squeeze(-1), negative_slope = self.alpha) # [N, N]
        
        attn_mask = -1e18*torch.ones_like(e)
        masked_e = torch.where(adj > 0, e, attn_mask)
        # print('masked e', masked_e)

        # adding self importance
        B = self.self_importance(masked_e) 

        # computing similarity scores based upon features of nodes
        # C = Parameter(torch.from_numpy(self.cosine_sim(h)).float().cuda(), requires_grad=False)
        C = torch.from_numpy(self.cosine_sim(h)).float().cuda()

        final_att = adj+B+C
        # final_att = adj+B

        attn_scores = F.softmax(final_att, dim = -1) # [N, N] #normalizing

        h_prime = torch.mm(attn_scores, Wh) # [N, F']

        return F.elu(h_prime) # [N, F']
        # return h_prime

    def self_importance(self, input_matrix):
        # adding importance to the same node
        max_values = torch.max(input_matrix, 1).values
        input_matrix += torch.diag(max_values).cuda()
        return input_matrix

    def cosine_sim(self, matrix):
        matrix = np.nan_to_num(matrix.detach().cpu().numpy())
        return(1-pairwise_distances(matrix, metric="cosine"))


class MultiHeadAGCN(nn.Module):
    # https://github.com/psh150204/GAT/blob/master/layer.py
    # multi head attention
    def __init__(self, in_features, out_features, num_heads, alpha=0.2, concat=False):
        super(MultiHeadAGCN, self).__init__()
        print('Multi ({}) head graph attention layer'.format(num_heads))
        self.concat = concat
        self.attentions = nn.ModuleList([AGCN(in_features, out_features, alpha) for _ in range(num_heads)])

        if concat:
            self.concat_W = nn.Linear(3*out_features, out_features, bias = False)
            nn.init.xavier_uniform_(self.concat_W.weight)

        
    def forward(self, input, adj):
        # input (= X) : a tensor with size [N, F]

        if self.concat :
            # concatenate
            outputs = []
            for attention in self.attentions:
                outputs.append(attention(input, adj))
            outputs = torch.cat(outputs, dim = -1)
            
            return self.concat_W(outputs) # [N, KF']

        else :
            # average
            output = None
            for attention in self.attentions:
                if output == None:
                    output = attention(input, adj)
                else:
                    output += attention(input, adj)
            
            return output/len(self.attentions) # [N, F']


class TResNet(nn.Module):

    def __init__(self, layers, in_chans=3, num_classes=1000, width_factor=1.0,
                 do_bottleneck_head=False,bottleneck_features=512):
        super(TResNet, self).__init__()
        print('A simple TResNet module is made')

        # JIT layers
        space_to_depth = SpaceToDepthModule()
        anti_alias_layer = AntiAliasDownsampleLayer
        global_pool_layer = FastAvgPool2d(flatten=True)

        # TResnet stages
        self.inplanes = int(64 * width_factor)
        self.planes = int(64 * width_factor)
        conv1 = conv2d_ABN(in_chans * 16, self.planes, stride=1, kernel_size=3)
        layer1 = self._make_layer(BasicBlock, self.planes, layers[0], stride=1, use_se=True,
                                  anti_alias_layer=anti_alias_layer)  # 56x56
        layer2 = self._make_layer(BasicBlock, self.planes * 2, layers[1], stride=2, use_se=True,
                                  anti_alias_layer=anti_alias_layer)  # 28x28
        layer3 = self._make_layer(Bottleneck, self.planes * 4, layers[2], stride=2, use_se=True,
                                  anti_alias_layer=anti_alias_layer)  # 14x14
        layer4 = self._make_layer(Bottleneck, self.planes * 8, layers[3], stride=2, use_se=False,
                                  anti_alias_layer=anti_alias_layer)  # 7x7

        # body
        self.body = nn.Sequential(OrderedDict([
            ('SpaceToDepth', space_to_depth),
            ('conv1', conv1),
            ('layer1', layer1),
            ('layer2', layer2),
            ('layer3', layer3),
            ('layer4', layer4)]))

        # head
        self.embeddings = []
        self.global_pool = nn.Sequential(OrderedDict([('global_pool_layer', global_pool_layer)]))
        self.num_features = (self.planes * 8) * Bottleneck.expansion
        if do_bottleneck_head:
            fc = bottleneck_head(self.num_features, num_classes,
                                 bottleneck_features=bottleneck_features)
        else:
            fc = nn.Linear(self.num_features , num_classes)
        self.head = nn.Sequential(OrderedDict([('fc', fc)]))

        # model initilization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, InPlaceABN):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # residual connections special initialization
        for m in self.modules():
            if isinstance(m, BasicBlock):
                m.conv2[1].weight = nn.Parameter(torch.zeros_like(m.conv2[1].weight))  # BN to zero
            if isinstance(m, Bottleneck):
                m.conv3[1].weight = nn.Parameter(torch.zeros_like(m.conv3[1].weight))  # BN to zero
            if isinstance(m, nn.Linear): m.weight.data.normal_(0, 0.01)

    def _make_layer(self, block, planes, blocks, stride=1, use_se=True, anti_alias_layer=None):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            layers = []
            if stride == 2:
                # avg pooling before 1x1 conv
                layers.append(nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=True, count_include_pad=False))
            layers += [conv2d_ABN(self.inplanes, planes * block.expansion, kernel_size=1, stride=1,
                                  activation="identity")]
            downsample = nn.Sequential(*layers)

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, use_se=use_se,
                            anti_alias_layer=anti_alias_layer))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks): layers.append(
            block(self.inplanes, planes, use_se=use_se, anti_alias_layer=anti_alias_layer))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.body(x)
        self.embeddings = self.global_pool(x)
        logits = self.head(self.embeddings)
        return logits


class TResNet_2AGCN(nn.Module):

    def __init__(self, model_params, layers, in_chans=3, num_classes=20, width_factor=1.0,
                 in_features=2048, out_features=2048):
        super(TResNet_2AGCN, self).__init__()
        print('\nTResNet-M + 2 AGCN blocks')
        
        feature_extractor = TResNet(layers=layers, num_classes=num_classes, in_chans=in_chans)
        
        self.body = feature_extractor.body
        self.global_pool = feature_extractor.global_pool
        
        # Loading adjancency matrix
        adj_file = model_params['args'].graph_path

        # this gives how many times a label appear with another label
        _adj = gen_A_copy(adj_file)   
        self.A = Parameter(torch.from_numpy(_adj).float())

        # Creating node features        
        inp_name = model_params['args'].feature_path
        with open(inp_name, 'rb') as f:
              self.inp = torch.tensor(pickle.load(f))
        f.close()
        in_features = self.inp.shape[1] 
        print('\nLoaded {}-dim node features from {}.'.format(in_features, inp_name))

        ##### The AGCN Network ######
        self.relu = nn.LeakyReLU(0.2)
        self.gat1 = MultiHeadAGCN(in_features, 1024, num_heads=3, alpha=model_params['args'].alpha)
        self.gat2 = MultiHeadAGCN(1024, out_features, num_heads=3, alpha=model_params['args'].alpha)

    def forward(self, features):
        # image feature learning
        features = self.body(features) # Batch size  x 14 x 14
        features = self.global_pool(features) # Batch size x 2048 (M)

        # # label classifier using adaptive GCN
        # C: Total number of categories/labels
        adj = gen_adj(self.A).detach() # always N x N adjancy matrix
        x = self.gat1(self.inp.float().cuda(), adj) # N x 1024
        x = self.relu(x) 
        x = self.gat2(x, adj) # N x 2048

        # image features combined with label learning
        x = x.transpose(0, 1) # 2048 x N
        x = torch.matmul(features, x)
        return x


class GraphConvolutionLayer(nn.Module):
    # https://github.com/psh150204/GAT/blob/master/layer.py
    def __init__(self, in_features, out_features):
        super(GraphConvolutionLayer,self).__init__()
        print('A simple GCN block is made')
        self.weight = nn.Parameter(torch.zeros(in_features, out_features, dtype = torch.float32))
        nn.init.xavier_uniform_(self.weight) # initialize as described in Glorot & Bengio (2010)
    
    def forward(self, input, adj):
        # input (= X) : a tensor with size [N, F]
        # adj (= A_hat) : a tensor with size [N, N]
        return torch.mm(adj, torch.mm(input, self.weight))
    
              
class TResNet_GCN(nn.Module):

    def __init__(self, model_params, layers, in_chans=3, num_classes=20, width_factor=1.0,
                 in_features=2048, out_features=2048):
        super(TResNet_GCN, self).__init__()
        print('\nTResNet-M + 2 simple GCN blocks')
        
        feature_extractor = TResNet(layers=layers, num_classes=num_classes, in_chans=in_chans)
        
        self.body = feature_extractor.body
        self.global_pool = feature_extractor.global_pool
        
        # Loading adjancency matrix
        adj_file = model_params['args'].graph_path

        # this gives how many times a label appear with another label
        _adj = gen_A_copy(adj_file)   
        self.A = Parameter(torch.from_numpy(_adj).float())

        # Creating node features        
        inp_name = model_params['args'].feature_path
        with open(inp_name, 'rb') as f:
              self.inp = torch.tensor(pickle.load(f))
        f.close()
        
        in_features = self.inp.shape[1] 
        print('\nLoaded {}-dim node features from {}.'.format(in_features, inp_name))

        ##### The AGCN Network ######
        self.relu = nn.LeakyReLU(0.2)
        self.gcn1 = GraphConvolutionLayer(in_features, out_features=1024)
        self.gcn2 = GraphConvolutionLayer(in_features=1024, out_features=out_features)

    def forward(self, features):
        # image feature learning
        features = self.body(features) # Batch size  x 14 x 14
        features = self.global_pool(features) # Batch size x 2048 (M)

        # # label classifier using adaptive GCN
        # C: Total number of categories/labels
        adj = gen_adj(self.A).detach() # always N x N adjancy matrix
        x = self.gcn1(self.inp.float().cuda(), adj) # N x 1024
        x = self.relu(x) 
        x = self.gcn2(x, adj) # N x 2048

        # image features combined with label learning
        x = x.transpose(0, 1) # 2048 x N
        x = torch.matmul(features, x)
        return x


class TResNet_1AGCN(nn.Module):

    def __init__(self, model_params, layers, in_chans=3, num_classes=20, width_factor=1.0,
                 in_features=2048, out_features=2048):
        super(TResNet_1AGCN, self).__init__()
        print('TResNet-M with 1 AGCN layer')

        # JIT layers
        space_to_depth = SpaceToDepthModule()
        anti_alias_layer = AntiAliasDownsampleLayer
        global_pool_layer = FastAvgPool2d(flatten=True)

        # TResnet stages
        self.inplanes = int(64 * width_factor)
        self.planes = int(64 * width_factor)
        conv1 = conv2d_ABN(in_chans * 16, self.planes, stride=1, kernel_size=3)
        layer1 = self._make_layer(BasicBlock, self.planes, layers[0], stride=1, use_se=True,
                                  anti_alias_layer=anti_alias_layer)  # 56x56
        layer2 = self._make_layer(BasicBlock, self.planes * 2, layers[1], stride=2, use_se=True,
                                  anti_alias_layer=anti_alias_layer)  # 28x28
        layer3 = self._make_layer(Bottleneck, self.planes * 4, layers[2], stride=2, use_se=True,
                                  anti_alias_layer=anti_alias_layer)  # 14x14
        layer4 = self._make_layer(Bottleneck, self.planes * 8, layers[3], stride=2, use_se=False,
                                  anti_alias_layer=anti_alias_layer)  # 7x7

        # body
        self.body = nn.Sequential(OrderedDict([
            ('SpaceToDepth', space_to_depth),
            ('conv1', conv1),
            ('layer1', layer1),
            ('layer2', layer2),
            ('layer3', layer3),
            ('layer4', layer4)]))

        self.global_pool = nn.Sequential(OrderedDict([('global_pool_layer', global_pool_layer)]))
        
        # Loading adjancency matrix
        adj_file = model_params['args'].graph_path

        # this gives how many times a label appear with another label
        _adj = gen_A_copy(adj_file)   
        self.A = Parameter(torch.from_numpy(_adj).float())

        # Creating node features        
        inp_name = model_params['args'].feature_path
        with open(inp_name, 'rb') as f:
              self.inp = torch.tensor(pickle.load(f))        
        in_features = self.inp.shape[1] 
        print('Loaded {}-dim node features from {}.'.format(in_features, inp_name))

        ##### The AGCN Network ######
        self.relu = nn.LeakyReLU(0.2)
        self.gat1 = MultiHeadAGCN(in_features, out_features, num_heads=3, alpha=model_params['args'].alpha)

        # model initilization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, InPlaceABN):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # residual connections special initialization
        for m in self.modules():
            if isinstance(m, BasicBlock):
                m.conv2[1].weight = nn.Parameter(torch.zeros_like(m.conv2[1].weight))  # BN to zero
            if isinstance(m, Bottleneck):
                m.conv3[1].weight = nn.Parameter(torch.zeros_like(m.conv3[1].weight))  # BN to zero
            if isinstance(m, nn.Linear): m.weight.data.normal_(0, 0.01)

    def _make_layer(self, block, planes, blocks, stride=1, use_se=True, anti_alias_layer=None, change=False):
      # change variable is used to change output of GAP layer in order to feed into GCN
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            layers = []
            if stride == 2:
                # avg pooling before 1x1 conv
                layers.append(nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=True, count_include_pad=False))
            
            if not change:
              layers += [conv2d_ABN(self.inplanes, planes * block.expansion, kernel_size=1, stride=1,
                                  activation="identity")]
            else:
              layers += [conv2d_ABN(self.inplanes, 2400, kernel_size=1, stride=1,
                                  activation="identity")]
            downsample = nn.Sequential(*layers)

        layers = []
        
        layers.append(block(self.inplanes, planes, stride, downsample, use_se=use_se,
                            anti_alias_layer=anti_alias_layer, change=change))

        self.inplanes = planes * block.expansion

        for i in range(1, blocks): 
          if change:
            layers.append(
            block(2400, planes, use_se=use_se, anti_alias_layer=anti_alias_layer, change=change)) 
          else:
             layers.append(
            block(self.inplanes, planes, use_se=use_se, anti_alias_layer=anti_alias_layer, change=change))   

        return nn.Sequential(*layers)

    def forward(self, features):
        # image feature learning
        features = self.body(features) # Batch size  x 14 x 14
        features = self.global_pool(features) # Batch size x 2048 (M)

        # # label classifier using AGCN
        # C: Total number of categories/labels
        adj = gen_adj(self.A) # always N x N adjancy matrix
        x = self.gat1(self.inp.float().cuda(), adj) # N x 1024
        x = self.relu(x) 

        # image features combined with label learning
        x = x.transpose(0, 1) # 2048 x N
        x = torch.matmul(features, x)
        return x


class GCNResNet(nn.Module):
    def __init__(self, model, num_classes, in_channel=300, t=0, adj_file=None, inp_name=None):
        super(GCNResNet, self).__init__()
        print("GCN+ResNet or ML-GCN created")
        self.features = nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
        )
        self.num_classes = num_classes
        self.pooling = nn.MaxPool2d(7, 7)
        
         # Getting node features
        with open(inp_name, 'rb') as f:
              self.inp = torch.tensor(pickle.load(f))
        f.close()
        in_features = self.inp.shape[1]
        print('\nLoaded {}-dim node features from {}.'.format(in_features, inp_name))

        self.gc1 = GraphConvolutionLayer(in_features, 1024)
        self.gc2 = GraphConvolutionLayer(1024, 2048)
        self.relu = nn.LeakyReLU(0.2)    
        _adj = gen_A(num_classes, t, adj_file)
        self.A = Parameter(torch.from_numpy(_adj).float())

    def forward(self, feature):
        feature = self.features(feature)
        feature = self.pooling(feature)
        feature = feature.view(feature.size(0), -1)
        
        adj = gen_adj(self.A).detach()
        x = self.gc1(self.inp.cuda(), adj)
        x = self.relu(x)
        x = self.gc2(x, adj)

        x = x.transpose(0, 1)
        x = torch.matmul(feature, x)
        return x
    

class ResNet(nn.Module):
    def __init__(self, model, num_classes):
        super(ResNet, self).__init__()
        self.model = model
        # import pdb; pdb.set_trace()
        self.model.fc =  nn.Sequential(
               nn.Linear(2048, 128),
               nn.ReLU(inplace=True),
               nn.Linear(128, num_classes))

    def forward(self, x):
        logits = self.model(x)
        return logits
   
   
    
def TResnetM_2AGCN(model_params):
    """Constructs a medium TResnet+GCN (IML-GCN) model.
    """
    in_chans = 3
    num_classes = model_params['num_classes']
    model = TResNet_2AGCN(model_params=model_params, layers=[3, 4, 11, 3], num_classes=num_classes, in_chans=in_chans)
    return model

def TResNetM_GCN(model_params):
    """Constructs a medium TResnet+GCN (IML-GCN) model.
    """
    in_chans = 3
    num_classes = model_params['num_classes']
    model = TResNet_GCN(model_params=model_params, layers=[3, 4, 11, 3], num_classes=num_classes, in_chans=in_chans)
    return model

def TResnetM_1AGCN(model_params):
    """Constructs a medium TResnet+GCN (IML-GCN) model.
    """
    in_chans = 3
    num_classes = model_params['num_classes']
    model = TResNet_1AGCN(model_params=model_params, layers=[3, 4, 11, 3], num_classes=num_classes, in_chans=in_chans)
    return model

def TResnetM(model_params):
    """Constructs a medium TResNet M model.
    """
    in_chans = 3
    num_classes = model_params['num_classes']
    model = TResNet(layers=[3, 4, 11, 3], num_classes=num_classes, in_chans=in_chans)
    return model

def gcn_resnet101(num_classes, t, pretrained=False, adj_file=None, in_channel=300, inp_name=None):
    model = models.resnet101(pretrained=pretrained)
    return GCNResNet(model, num_classes, t=t, adj_file=adj_file, in_channel=in_channel, inp_name=inp_name)

def resnet50(num_classes, pretrained=True):
    print("Simple ResNet50 is created")    
    model = models.resnet50(pretrained=pretrained)
    return ResNet(model, num_classes)

def resnet101(num_classes, pretrained=True):
    print("Simple ResNet101 is created")
    model = models.resnet101(pretrained=pretrained)
    return ResNet(model, num_classes)