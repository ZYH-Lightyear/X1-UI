"""Rigid pose conversion only; IK remains in KSystem."""
import math


def quat_mul(a, b):
    x,y,z,w=a; X,Y,Z,W=b
    return [w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W,w*W-x*X-y*Y-z*Z]


def relative_pose(parent, child):
    inv=[-parent[3],-parent[4],-parent[5],parent[6]]
    delta=[child[k]-parent[k] for k in range(3)]+[0.]
    xyz=quat_mul(quat_mul(inv,delta),parent[3:])[:3]
    q=quat_mul(inv,child[3:]);n=math.sqrt(sum(x*x for x in q))
    return xyz+[x/n for x in q]
