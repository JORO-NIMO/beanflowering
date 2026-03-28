import torch, timm, cv2, numpy as np
model = timm.create_model('efficientnet_b0', pretrained=True)
model.eval()

def get_embedding(path):
    img = cv2.imread(path)
    img = cv2.resize(img,(224,224))/255.0
    img = np.transpose(img,(2,0,1))
    img = torch.tensor(img).float().unsqueeze(0)
    with torch.no_grad():
        feat = model.forward_features(img)
    return feat.flatten().numpy()
