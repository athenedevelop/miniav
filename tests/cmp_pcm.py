import sys, numpy as np
a=np.frombuffer(open(sys.argv[1],'rb').read(),dtype='<i2').astype(np.float64)
b=np.frombuffer(open(sys.argv[2],'rb').read(),dtype='<i2').astype(np.float64)
n=min(len(a),len(b))
print("len mine",len(a),"ref",len(b),end="  ")
if n==0: print("EMPTY"); sys.exit()
best=None
for off in (0,):
    d=a[:n]-b[:n]; sig=np.sum(b[:n]**2)+1e-9; err=np.sum(d**2)+1e-9
    print("maxdiff %d  SNR %.1f dB  rms_ref %.0f rms_me %.0f"%(np.max(np.abs(d)),10*np.log10(sig/err),np.sqrt(sig/n),np.sqrt(np.sum(a[:n]**2)/n)))
