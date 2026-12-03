import torch
import numpy as np
from tqdm import tqdm
import gc
import torch.nn.functional as F


def amp_autocast(train_config):
    device_type = "cuda" if str(train_config.device).startswith("cuda") else "cpu"
    return torch.amp.autocast(device_type=device_type, enabled=device_type == "cuda")


def predict(train_config, model, dataloader):
    """Extract one descriptor per image for retrieval."""
    model.eval()

    img_features_list = []
    ids_list = []

    with torch.no_grad():
        bar = tqdm(dataloader, total=len(dataloader), disable=not train_config.verbose)

        for batch in bar:
            if isinstance(batch, (tuple, list)) and len(batch) == 2:
                img, ids = batch
            else:
                img, ids = batch, None

            img = img.to(train_config.device, non_blocking=True)

            with amp_autocast(train_config):
                features = model(img)
                if train_config.normalize_features:
                    features = F.normalize(features, dim=-1)

            img_features_list.append(features.detach().cpu().to(torch.float32))
            if ids is not None:
                ids_list.append(ids.cpu() if torch.is_tensor(ids) else torch.tensor(ids))

            if len(img_features_list) % 100 == 0:
                torch.cuda.empty_cache()

        img_features = torch.cat(img_features_list, dim=0)
        ids = torch.cat(ids_list, dim=0) if ids_list else None

        if str(train_config.device).startswith("cuda"):
            img_features = img_features.to(train_config.device)
            if ids is not None:
                ids = ids.to(train_config.device)

    return img_features, ids


def evaluate(config,
                  model,
                  query_loader,
                  gallery_loader,
                  ranks=[1, 5, 10],
                  step_size=1000,
                  cleanup=True):
    
    
    print("Extract Features:")
    img_features_query, ids_query = predict(config, model, query_loader)
    img_features_gallery, ids_gallery = predict(config, model, gallery_loader)
    
    gl = ids_gallery.cpu().numpy()
    ql = ids_query.cpu().numpy()
    
    print("Compute Scores:")
    CMC = torch.IntTensor(len(ids_gallery)).zero_()
    ap = 0.0
    for i in tqdm(range(len(ids_query))):
        ap_tmp, CMC_tmp = eval_query(img_features_query[i], ql[i], img_features_gallery, gl)
        if CMC_tmp[0]==-1:
            continue
        CMC = CMC + CMC_tmp
        ap += ap_tmp
    
    AP = ap/len(ids_query)*100
    
    CMC = CMC.float()
    CMC = CMC/len(ids_query) # average CMC
    
    # top 1%
    top1 = round(len(ids_gallery)*0.01)
    
    string = []
             
    for i in ranks:
        string.append('Recall@{}: {:.4f}'.format(i, CMC[i-1]*100))
        
    string.append('Recall@top1: {:.4f}'.format(CMC[top1]*100))
    string.append('AP: {:.4f}'.format(AP))             
        
    print(' - '.join(string)) 
    
    # cleanup and free memory on GPU
    if cleanup:
        del img_features_query, ids_query, img_features_gallery, ids_gallery
        gc.collect()
        # torch.cuda.empty_cache()
    
    return CMC[0]


def eval_query(qf,ql,gf,gl):


    # print("gf shape:", gf.shape)
    # print("qf shape:", qf.shape)
    # print("qf.unsqueeze(-1) shape:", qf.unsqueeze(-1).shape)
    score = gf @ qf.unsqueeze(-1)

    score = score.squeeze().cpu().numpy()
 
    # predict index
    index = np.argsort(score)  # from small to large
    index = index[::-1]    

    # good index
    query_index = np.argwhere(gl==ql)
    good_index = query_index

    # junk index
    junk_index = np.argwhere(gl==-1)
    
    
    
    CMC_tmp = compute_mAP(index, good_index, junk_index)
    return CMC_tmp


def compute_mAP(index, good_index, junk_index):
    ap = 0
    cmc = torch.IntTensor(len(index)).zero_()
    if good_index.size==0:   # if empty
        cmc[0] = -1
        return ap,cmc

    # remove junk_index
    mask = np.isin(index, junk_index, invert=True)
    index = index[mask]

    # find good_index index
    ngood = len(good_index)
    mask = np.isin(index, good_index)
    rows_good = np.argwhere(mask==True)
    rows_good = rows_good.flatten()
    
    cmc[rows_good[0]:] = 1
    for i in range(ngood):
        d_recall = 1.0/ngood
        precision = (i+1)*1.0/(rows_good[i]+1)
        if rows_good[i]!=0:
            old_precision = i*1.0/rows_good[i]
        else:
            old_precision=1.0
        ap = ap + d_recall*(old_precision + precision)/2

    return ap, cmc




