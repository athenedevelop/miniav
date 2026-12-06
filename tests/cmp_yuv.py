import sys,numpy as np
a=np.fromfile(sys.argv[1],np.uint8);b=np.fromfile(sys.argv[2],np.uint8)
W,H=int(sys.argv[3]),int(sys.argv[4]);fs=W*H*3//2
na,nb=len(a)//fs,len(b)//fs
print("frames mine",na,"ref",nb,end="  ")
for f in range(min(na,nb)):
    x=a[f*fs:(f+1)*fs].astype(int);y=b[f*fs:(f+1)*fs].astype(int)
    if (x!=y).any():
        d=np.abs(x-y);print("first mismatch frame",f,"maxdiff",d.max(),"count",(d>0).sum());
        yy=np.argwhere(d[:W*H].reshape(H,W)>0)
        print("first bad luma px (y,x)",yy[0] if len(yy) else None);break
else: print("BIT-EXACT" if na==nb else "partial match")
