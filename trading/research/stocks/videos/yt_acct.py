"""The same rules in a three-position account: alone, and filling the slots the live rule leaves empty. python3 yt_acct.py alone|fill FROM TO"""
from yt_rules import *
import sys; ks=list(F)[int(sys.argv[2]):int(sys.argv[3])]; how=sys.argv[1]
R=[(k,F[k]) for k in ks]
if how=='alone': accts([('LIVE RULE',LIVE_D)],n=12,rank=SC); accts(R,n=12,head=False)
else: accts([('LIVE RULE, empty slots stay empty',None)]+R,n=12,live=True)
