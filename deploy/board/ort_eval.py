import json, os, statistics, time
import numpy as np, onnxruntime as ort
BASE='/userdata/pulseppg_npu'
d=np.load(f'{BASE}/test_vectors.npz'); X=d['x'].astype(np.float32); E=d['emb'].astype(np.float64)
n=min(100,len(X))
out={}
for tag,mp,nt in (('fp32_ort',f'{BASE}/encoder_fp32.onnx',4),('int8_qdq_ort',f'{BASE}/encoder_int8_static.onnx',4)):
    so=ort.SessionOptions(); so.intra_op_num_threads=nt; so.inter_op_num_threads=1
    so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s=ort.InferenceSession(mp,so,providers=['CPUExecutionProvider']); nm=s.get_inputs()[0].name
    for i in range(3): s.run(None,{nm:X[i][None,:,:]})
    lat=[];emb=[]
    for i in range(n):
        t=time.perf_counter(); o=s.run(None,{nm:X[i][None,:,:]})[0]; lat.append((time.perf_counter()-t)*1000)
        emb.append(np.asarray(o).reshape(-1))
    Eh=np.stack(emb); c=np.sum(Eh*E[:n],1)/(np.linalg.norm(Eh,axis=1)*np.linalg.norm(E[:n],axis=1)+1e-12)
    out[tag]={'threads':nt,'mean_ms':round(statistics.fmean(lat),2),'p50':round(statistics.median(lat),2),
              'cos_mean':round(float(c.mean()),4),'cos_min':round(float(c.min()),4),'cos_p05':round(float(np.percentile(c,5)),4),
              'rel_l2':round(float(np.mean(np.linalg.norm(Eh-E[:n],axis=1)/np.linalg.norm(E[:n],axis=1))),4),'n':n}
    print(tag, out[tag], flush=True)
json.dump(out,open(f'{BASE}/ort_eval.json','w'),indent=2)
