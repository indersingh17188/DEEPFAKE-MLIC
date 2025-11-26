import logging

logger = logging.getLogger(__name__)

from ..tresnet import TResnetM_2AGCN, TResnetM_1AGCN, TResnetM, gcn_resnet101, TResNetM_GCN, resnet50, resnet101



def create_model(args):
    """Create a model
    """
    model_params = {'args': args, 'num_classes': args.num_classes}
    args = model_params['args']
    args.model_name = args.model_name.lower()

    if args.model_name=='tresnet_m_2agcn':
        model = TResnetM_2AGCN(model_params)
    elif args.model_name=='tresnet_m_1agcn':
        model = TResnetM_1AGCN(model_params)
    elif args.model_name=='tresnet_m':
        model = TResnetM(model_params)
    elif args.model_name=='tresnet_m_gcn':
        model = TResNetM_GCN(model_params)
    elif args.model_name=='gcn_resnet101':
        model = gcn_resnet101(args.num_classes, args.t, pretrained=True, 
                              adj_file=args.graph_path, inp_name=args.feature_path)
    elif args.model_name=='resnet50':
        model = resnet50(args.num_classes, pretrained=True)
    elif args.model_name=='resnet101':
        model = resnet101(args.num_classes, pretrained=True)
    else:
        print("model: {} not found !!".format(args.model_name))
        exit(-1)

    return model
