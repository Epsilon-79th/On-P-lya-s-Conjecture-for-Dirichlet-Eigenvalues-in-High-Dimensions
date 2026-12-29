"""Rational verification for the bounds in Pólya's Dirichlet conjecture.

Run "python -B verify_constants.py" for all numerical certificates.
Use "--quick" to check the parameter comparisons using the embedded tables.
The tables and integer matrices are at the end of the file.
"""

import csv
import sys
from fractions import Fraction as F
from functools import lru_cache
from io import StringIO
from math import comb, factorial, floor, gcd, isqrt, lcm, log

import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O. The certificates require assertions.")


# Rational enclosures and polynomial operations

def exp_bounds(x, terms=40):
    """Taylor and geometric remainder for nonnegative rational x."""
    x=F(x)
    assert 0 <= x < terms
    term = total = F(1)
    for i in range(1, terms + 1):
        term *= x / i
        total += term
    return total, total + term * x / (terms + 1) / (1 - x / (terms + 2))


def exp_upper(x):
    return exp_bounds(F(x))[1]


def exp_minus(x):
    return 1 / exp_bounds(F(x) / 16)[0] ** 16


def round_down(t,places=12):
    return F(t*10**places//1,10**places)


def round_up(t,places=12):
    return -round_down(-t,places)


@lru_cache(None)
def ex(t):
    if t<0:
        a,b=ex(-t)
        return 1/b,1/a
    assert t<40
    a,b=exp_bounds(F(t)/4,60)
    return round_down(a**4,22),round_up(b**4,22)


@lru_cache(None)
def ln(t):
    # log() is used only to find a candidate. Its enclosure is verified by exponentiation.
    i=floor(log(float(t))*10**11)
    a,b=F(i-1,10**11),F(i+2,10**11)
    assert ex(a)[1] < t < ex(b)[0]
    return a,b


def times(*args):
    coeffs = [1]
    for other in args:
        a = [0] * (len(coeffs)+len(other)-1)
        for i, x in enumerate(coeffs):
            for j, y in enumerate(other):
                a[i+j] += x*y
        coeffs = a
    return coeffs


def minus(f,g):
    length = max(len(f),len(g))
    return [a-b for a,b in zip(f+[0]*(length-len(f)), g+[0]*(length-len(g)))]


def positive(b,depth=0):
    # Bernstein basis, de Casteljau subdivision at 1/2.
    if min(b) >= 0:
        return 1
    assert depth < 20 and b[0] >= 0 and b[-1] >= 0
    left, right = [b[0]], [b[-1]]
    while len(b) > 1:
        b = [(a+c)/2 for a,c in zip(b,b[1:])]
        left.append(b[0])
        right.append(b[-1])
    return positive(left,depth+1)+positive(right[::-1],depth+1)


def upper_sqrt(x, digits=12):
    x = F(x)
    r = 10**digits
    return F(isqrt(x.numerator*r*r//x.denominator)+1, r)


def bern(poly):
    n=len(poly)-1
    return [sum(F(comb(i,j)*poly[j],comb(n,j)) for j in range(i+1)) for i in range(n+1)]


def checkpoly(poly):
    return positive(bern(poly))


def plus(f,g):
    return minus(f,[-v for v in g])


def split(b):
    l, r = [b[0]], [b[-1]]
    while len(b) > 1:
        b = [(x+y)/2 for x, y in zip(b, b[1:])]
        l.append(b[0])
        r.append(b[-1])
    return l, r[::-1]


def ceil(x):
    return -(-x.numerator//x.denominator)


def up(x,d=10**13):
    return F(ceil(d*x),d)


def down(x,d=10**13):
    return F(int(d*x),d)


# Transverse multipliers, support masks and exterior frequencies

ANGULAR_SCALE = 10**18


def check_matrix(K):
    """Every restricted form is positive definite by Bareiss elimination."""
    n = len(K)//3
    assert n*3 == len(K) and all(len(row)==3*n for row in K)
    assert all(K[i][j]==K[j][i] and type(K[i][j]) is int
               for i in range(3*n) for j in range(3*n))
    for mask in range(1<<n):
        L = [i for i in range(3*n) if (i%3==2)==(mask>>(i//3)&1)]
        a = [[K[i][j] for j in L] for i in L]
        prev = 1
        for k in range(len(a)):
            p = a[k][k]
            assert p>0, (mask,k,p)
            for i in range(k+1,len(a)):
                for j in range(k+1,len(a)):
                    a[i][j] = (a[i][j]*p-a[i][k]*a[k][j])//prev
            prev = p
    return n


def weights(record):
    out = {}
    u = F(record['weight'],1000)
    assert 0<u<=1
    for g in record['grids']:
        K=g['Q']
        n=check_matrix(K)
        points=g['points'] if 'points' in g else [j*g['step'] for j in range(n)]
        assert len(points)==n and all(type(x) is int for x in points)
        assert points[0]==0 and all(x<y for x,y in zip(points,points[1:]))
        for i in range(n):
            for j in range(i,n):
                a,b,c=[r[3*j:3*j+3] for r in K[3*i:3*i+3]]
                entries=(a[0],b[0]-a[1],b[1],a[2]+c[0],b[2]-c[1],c[2])
                w=out.setdefault(points[j]-points[i],[F(0)]*6)
                for h,z in enumerate(entries):
                    w[h]+=u*(1+(i!=j))*z/(n*10**9)
    out[0][3] += 2*(1-u)*F(record['h'],1000)
    assert sum(abs(x) for row in out.values() for x in row)<10000
    return out


@lru_cache(maxsize=60000)
def sphere(d,a,b):
    # E cos(tw), E w sin(tw), E w^2 cos(tw), t=a/b.
    if not a:
        return ANGULAR_SCALE,0,ANGULAR_SCALE//d
    p=(a+b-1)//b
    assert p<=1500
    M=2*p+34
    scale=10**(p//2+41)
    t=scale
    f=j=h=0
    for i in range(0,2*M,2):
        f+=t
        j+=t*a//((d+i)*b)
        h+=t*(i+1)//(d+i)
        t=(-t*a*a)//(b*b*(i+2)*(d+i))
    return f*ANGULAR_SCALE//scale,j*ANGULAR_SCALE//scale,h*ANGULAR_SCALE//scale


def angular(d,a,b):
    g=gcd(a,b)
    return sphere(d,a//g,b//g)


def curvatures(w):
    # Bound the operator norm by the sum of absolute entry bounds.
    lo,hi=F(2+2*6**2),F(6)
    for s,row in w.items():
        for v,p in zip(row,[0,1,2,0,1,0]):
            t=F(s,100)
            lo+=abs(v)*(t*t*F(3,2)**p+2*t*p*F(3,2)**(p-1)+p*(p-1))
        for v,p in zip(row,[2,1,0,1,0,0]):
            hi+=abs(v)*(t*t+2*t*p+p*(p+1))
    return int(lo)+1,int(hi)+1


def moments(d,w):
    U=lcm(*(x.denominator for row in w.values() for x in row))
    data=[(k,*(int(x*U) for x in row)) for k,row in w.items()]
    def calc(i,H):
        a0=a1=a2=b0=b1=c=0
        for s,x,y,z,u,v,t in data:
            f,j,h=angular(d,i*s,100*H)
            a0+=x*f
            a1+=y*j
            a2+=z*h
            b0+=u*f
            b1+=v*j
            c+=t*f
        return a0,a1,a2,b0,b1,c
    return calc,U*ANGULAR_SCALE


def exterior(d,w,R):
    # monotonicity of F^2+(F')^2
    a=b=c=F(0)
    for s,(x,y,z,u,v,t) in w.items():
        if s:
            f,j,_=angular(d,R*s,100)
            E=F(1+isqrt((abs(f)+3)**2+(abs(j)+3)**2),ANGULAR_SCALE)
            h=E*(1+F(100*(d-1),R*s))
        else:
            E,h=F(1),F(1,d)
        a+=(abs(x)/R**2+abs(y)/R)*E+abs(z)*h
        b+=(abs(u)/R+abs(v))*E
        c+=abs(t)*E
    return c<1 and 4*(1-c)*(1-F(1,R**2)-a)>b*b


def high(d,w,calc,D,J):
    if d==1:
        g=gcd(*w)
        R=2+(629+g-1)//g
        assert (2*R-3)*g>1258
    else:
        R=next(r for r in [16,24,32,48,64,96,128,192,256,384] if exterior(d,w,r))
    def margin(i,H,inf):
        x,y,z,u,v,c=calc(i,H)
        if inf:
            a,b=D-z,v
        else:
            a=D-z-(((D+x)*H+y*i)*H)//(i*i)
            b=v+u*H//i
        C=D-c
        return (a+C-isqrt((a-C)**2+b*b)-1)//2-D//10**11
    def visit(i,H,left,right,inf):
        if 8*H*H*min(left,right)>=D*J:
            return
        assert min(left,right)>0 and H<2**19,(d,i,H,left/D,right/D,inf)
        j=2*i+1
        mid=margin(j,2*H,inf)
        visit(2*i,2*H,left,mid,inf)
        visit(j,2*H,mid,right,inf)
    for inf in range(1+(d==1)):
        a=margin(3,2,inf)
        for i in range(3,2*R):
            b=margin(i+1,2,inf)
            visit(i,2,a,b,inf)
            a=b
    return R


# Bernstein coefficients and the integrated affine multiplier

N=31
D=10**22
L=10**10
P=10**36
E=D//10**17


def polynomials(d,w):
    # Three independent entries of M(0), represented in u=r^2.
    A,B,C=([F(0)]*(N+1) for _ in range(3))
    A[0],A[1],C[0]=-1,1,1
    for s,(x,y,z,l,f,g) in w.items():
        if not s:
            A[0]-=x
            A[1]-=z/d
            B[0]+=l
            C[0]-=g
            continue
        h=F(s,100)
        assert 0<h<=F(31,5)
        T=F(1)
        for j in range(N+1):
            k=2*j
            A[j]-=T*(x-k*y/h-k*(k-1)*z/(h*h))
            B[j]+=T*(l-k*f/h)
            C[j]-=T*g
            T*=-h*h/((k+2)*(d+k))
    # Common error including approximation, coefficient and Bernstein roundoff.
    assert 3*10**4*F(93,10)**62/factorial(62)+sum(F(9,4)**j for j in range(N+1))/P+F(1,D)<F(E,2*D)
    return A,B,C


def transform(polys,H):
    G=lcm(*(comb(N,j) for j in range(N+1)))
    base=P*H**(2*N)*G
    factors=[[comb(j,k)*G//comb(N,k) for k in range(j+1)] for j in range(N+1)]
    raw=[[(p*P//1)*H**(2*(N-j)) for j,p in enumerate(poly)] for poly in polys]
    def coefficients(poly,i):
        # Shift by i^2 and dilate by 2i+1, then switch to Bernstein coefficients.
        start=i*i
        v=poly.copy()
        # At step k the polynomial from degrees k,...,N is already shifted.
        for k in range(N,0,-1):
            for j in range(k-1,N):
                v[j]+=start*v[j+1]
        v=[x*(2*i+1)**j for j,x in enumerate(v)]
        return [sum(x*y for x,y in zip(v,row))*D//base for row in factors]
    def calc(i):
        A,B,C=[coefficients(p,i) for p in raw]
        return [(a-E,b,c-E) for a,b,c in zip(A,B,C)]
    return calc


def bernstein_cell(abc):
    # m values in units 1/L. Matrix entries scale D N^2 L^2.
    W=N*L
    R=N*N*L**2
    def least(t,loss=0):
        a,b,c=t
        assert 0<c<D
        X,Y,Z=4*D*(D-c),4*b*D*W,4*c*(a*R-D*loss)-b*b*R
        if Z>=0:return 0
        assert Y>0
        return (Y-isqrt(Y*Y+4*X*Z)+2*X-1)//(2*X)
    # Begin with the two endpoint roots, then translate the whole line.
    l=(least(abc[0])+N-1)//N
    h=(least(abc[-1])+N-1)//N
    add=0
    for j,t in enumerate(abc):
        m=(N-j)*l+j*h
        loss=(j*(N-j)*(l-h)**2+N-2)//(N-1)
        add=max(add,(least(t,loss)-m+N-1)//N)
    # Recheck every matrix inequality after choosing the common shift.
    l+=add
    h+=add
    for j,(a,b,c) in enumerate(abc):
        m=(N-j)*l+j*h
        loss=(j*(N-j)*(l-h)**2+N-2)//(N-1)
        assert 4*c*(a*R+D*(m*m-loss))>=(b*W-2*D*m)**2
    assert l>=0 and h>=0
    return l,h


def low(d,w,H):
    assert H>0 and H%2==0
    calc=transform(polynomials(d,w),H)
    mass=inside=0
    for i in range(3*H//2):
        l,h=bernstein_cell(calc(i))
        j=i+1
        dm=j**d-i**d
        # m = l +(h-l)(r^2 H^2-i^2)/(2i+1).
        num=d*(j**(d+2)-i**(d+2))-(d+2)*i*i*dm
        mass+=l*(d+2)*dm+F((h-l)*num,2*i+1)
        if j==H:inside=mass
    return mass/((d+2)*L*H**d),inside/((d+2)*L*H**d)

# Outward-rounded entries printed in the paper.


def check_mass(n,mass,radius,curvature):
    rows={
        2:(F('0.95688170'),F('0.82078912794'),34,368),
        3:(F('0.94488608'),F('0.72583776319'),384,40),
        4:(F('0.94365523'),F('0.66149175698'),96,35),
        5:(F('0.94552898'),F('0.61349582124'),48,33),
        6:(F('0.94849548'),F('0.57525989803'),48,39),
        7:(F('0.95165324'),F('0.54372134100'),48,41),
        8:(F('0.95479939'),F('0.51680821816'),48,43),
        9:(F('0.95766580'),F('0.49366972866'),48,39),
        10:(F('0.96027821'),F('0.47340743160'),48,44),
        11:(F('0.96262976'),F('0.45549189754'),64,58),

    }
    c,U,R,K=rows[n]
    assert 0<=U-mass<F(1,10**11)
    assert radius==R and curvature==K
    ideal=F(1) if n%2 else F(3141592653589793238,4*10**18)
    for j in range(3 if n%2 else 4,n+1,2):
        ideal*=F(j-1,j)
    assert c**n * U**2 < ideal**2


# Dimension 2

def certify_plane():
    record=DATA["2"]
    assert all(len(g["Q"])==15 for g in record["grids"])
    w=weights(record)
    total,inside=low(1,w,1024)
    calc,den=moments(1,w)
    R=high(1,w,calc,den,curvatures(w)[1])
    pi_lo=F(3141592653589793238,10**18)
    k=record["lower"]
    assert 0<inside<=total
    assert F(k,10**7)*total<pi_lo/4
    print(2,k,"R",R,"mass",float(total),"inside",float(inside),"outside",float(total-inside),flush=True)
    check_mass(2,total,R,curvatures(w)[1])
    return k


# Angular curvature bound and dimensions 9–10

def curvature(d,w):
    # For r>=3/2, bound derivatives using moments of |U| instead of 1.
    t=F(2,3)
    bound=6*t**4
    mu=[F(1),F(1),F(1,d),F(1,d),F(3,d*(d+2))]
    for s,row in w.items():
        h=F(s,100)
        for v,j,k in zip(row,(2,1,0,1,0,0),(0,1,2,0,1,0)):
            bound+=abs(v)*t**j*(h*h*mu[k+2]+2*j*t*h*mu[k+1]+j*(j+1)*t*t*mu[k])
    return int(bound)+1


def certify_upper(n,record=None):
    if record is None:
        record=DATA[str(n)]
    d=n-1
    w=weights(record)
    assert 2<=n and max(w)<=620
    mesh=record['mesh']
    mass,inside=low(d,w,mesh)
    ideal=F(1) if n%2 else F(3141592653589793238,4*10**18)
    for j in range(3 if n%2 else 4,n+1,2):
        ideal*=F(j-1,j)
    k=record['lower']
    assert F(k,10**8)**n * mass**2<ideal**2
    assert 0<inside<=mass
    calc,den=moments(d,w)
    radius=high(d,w,calc,den,curvature(d,w))
    print(n,k,'R',radius,'inside',round(float(inside),11),'outside',round(float(mass-inside),11),flush=True)
    check_mass(n,mass,radius,curvature(d,w))
    return k


# Dimensions 3–8 and 11

def certify_sections(n,record=None):
    a=DATA[str(n)] if record is None else record
    assert a['mesh']==1024 and all(len(g['Q'])==24 for g in a['grids'])
    if n==4:
        assert [g['points'] for g in a['grids']]==[
            [0,36,57,73,85,101,122,158],[0,64,110,146,172,208,254,318]]
    else:
        assert [g['step'] for g in a['grids']]==[20,46]
    d=n-1
    w=weights(a)
    u=F(a['scalar'],10**6)
    assert 0<u<2
    w={s:[v*u for v in row] for s,row in w.items()}
    assert max(w)<=620 and sum(abs(x) for row in w.values() for x in row)<10000
    mass,inside=low(d,w,a['mesh'])
    assert 0<inside<=mass
    ideal=F(1) if n%2 else F(3141592653589793238,4*10**18)
    for j in range(3 if n%2 else 4,n+1,2):
        ideal*=F(j-1,j)
    k=a['lower']
    assert F(k,10**8)**n*mass**2<ideal**2
    calc,D=moments(d,w)
    radius=high(d,w,calc,D,curvature(d,w))
    print(n,k,'R',radius,'inside',float(inside),'outside',float(mass-inside),flush=True)
    check_mass(n,mass,radius,curvature(d,w))
    return k


# Gaussian gradient majorants and heat loss

def floor_fraction(x,d=10**12):
    return F(x*d//1,d)


def pi():
    def atan(n):
        terms = [F((-1)**k,(2*k+1)*n**(2*k+1)) for k in range(21)]
        return sum(terms[:-1]),sum(terms)
    a,b = atan(5)
    c,d = atan(239)
    return floor_fraction(16*a-4*d,10**18), -floor_fraction(4*c-16*b,10**18)


def anchors(points=(0,1,2,3,4,5,6,8,10,12),scale=1000):
    p, q = pi()
    for s in points:
        terms = [F((-s)**k,2**k*factorial(k)*(2*k+1)) for k in range(61)]
        L, U = sum(terms[:-1]),sum(terms)
        assert 0<L<=U
        f, g = floor_fraction(1-2*s*U**2/p),1-2*s*L**2/q
        m = floor_fraction(2*L/(q*g*exp_bounds(F(s,2))[1]))
        n = 2*U*exp_minus(F(s,2))/(p*f)
        assert 0<m<=n and f>0
        a = floor_fraction(1/n,scale)
        c = -floor_fraction(-2*exp_minus(s*a*m)/p)
        assert F(3,2)<a<2
        yield a,c,f


def heat_poly(Q,lam,A,bounds):
    # b=sqrt(1-a). Use polynomials in b and multiply 1-f' by b.
    x = [1,0,-1]
    P,R,u = [0],[0,1],[1]
    for j,h in enumerate(A):
        P = plus(P,times([h],u))
        R = minus(R,times([h],u,[-1,0,2*j+2]))
        u = times(u,x)
    M = minus([Q-lam/4],times([1/(4*lam)],x,P,P))
    checkpoly(M)

    def pad(poly):
        return bern(poly+[0]*(len(M)-len(poly)))

    def test(lo,hi,H,R0,R1,depth=0):
        b = (lo+hi)/2
        a,c,f = min(bounds,key=lambda v: float(v[1])*float(b)**float(2*v[0]-3)/float(v[2])**float(v[0]))
        j,d = a.numerator,a.denominator
        e = 2*a-3
        w = F(int(float(c)*float(b)**float(e)/float(f)**float(a)*10**10)+5,10**10)
        assert w>0 and (w/c)**d*f**j>=b**(2*j-3*d)
        if all(x>=w*((1-e)*y+(e/b)*z) for x,y,z in zip(H,R0,R1)):
            return 1
        assert depth < 20
        left,right=zip(*map(split,(H,R0,R1)))
        return test(lo,b,*left,depth+1)+test(b,hi,*right,depth+1)
    return test(F(0),F(1),pad(M),pad(R),pad([0]+R))


HEAT_Q = F(".50342")


def heat():
    P=[F(i,10**7) for i in (2820118,596586,678370,-3449291,17709098,-47414764,72654407,-58589290,19699603)]
    return heat_poly(HEAT_Q,F(".1852584"),P,list(anchors([F(j,4) for j in range(45)],2000)))


# Weighted estimates in dimensions 12–88

U=10**7
R=10**8
G=10000
H=22


def angles(n,b):
    # Uniform grid to min(1, 5/sqrt(n)), then one cell to 1.
    count=max(b,isqrt(b*b*n//25))
    L=128*count
    a=[isqrt((L*L-j*j)**(n-3)*10**24) for j in range(L+1)]
    d=sum(a[1:])
    edges=list(range(b+1))
    if b<count: edges.append(count)
    w=[U*(sum(a[128*j:128*k])+128*(k-j))//d+1 for j,k in zip(edges,edges[1:])]
    assert 0<d and U<=sum(w)<=2*U and min(w)>0
    return np.array(w,dtype=np.int64)[:,None],np.array(edges,dtype=np.int64)[:,None],count


def radial(n,m):
    # Integrate linear endpoint weights against the power times the secant of exp.
    p=F(n,2)
    size=n*m//2
    B=2**256
    e=ceil(B*exp_bounds(p,180)[1])
    step=ceil(B*exp_minus(F(1,m)))
    a=(2*m-1)
    left=[]
    right=[]
    prev=0
    for i in range(size+24*m):
        val=isqrt((i+1)**n*B**2//(size**n))
        # J_k = integral rho_power(v) (mv)^k, k=0,1,2. Common scale B*(n+2)*(n+4).
        A=(val-prev)*(n+2)*(n+4)
        D=((i+1)*val-i*prev)*n*(n+4)
        E=((i+1)**2*val-i*i*prev)*n*(n+2)
        Y=D-i*A
        Z=E-2*i*D+i*i*A
        # exponential upper e*(1-a*t/(2*m*m)), t=mv-i. Pad for power floors.
        pad=(2*n+10)**2*(i+2)**2*100*m*m
        den=B*B*(n+2)*(n+4)*2*m*m
        L=2*m*m*(A-Y)-a*(Y-Z)+pad
        K=2*m*m*Y-a*Z+pad
        left.append(R*L*e//den+1)
        right.append(R*K*e//den+1)
        prev=val
        e=e*step//B+1
    assert min(left+right)>0 and sum(left)+sum(right)<24*R
    return [np.array(z,dtype=np.int64) for z in (left,right)]


def exptab(n,m,K):
    # q = (K/100) exp(y). Lower bounds in units of 1/(mG), clipped.
    B=2**208
    # Lower bounds, including zero in the left tail. Clipping can only lower the tangent.
    high=exp_bounds(F(n,2),180)[1]
    v=B*high.denominator//high.numerator
    s=int(B*exp_bounds(F(1,m))[0])
    t=[]
    for j in range((n//2+25+H)*m):
        t.append(min(10**13,m*G*K*v//(100*B)))
        v=v*s//B
    assert 0<=min(t) and max(t)*(m+m//3+1)<2**63
    return np.array(t,dtype=np.int64)


def middle_cell(j,j1,n,m,args,rad,ang,ex):
    c,_,d,L,B,F0,K=args
    r=np.arange(len(rad[0]),dtype=np.int64)
    y=r+j-n*m//2
    Y=r+1+j1-n*m//2
    l=np.maximum(np.maximum(y,-Y),0)*100
    h=np.maximum(np.abs(y),np.abs(Y))*100
    active=np.flatnonzero(l*l < 40000*(r+1)*j1)
    v=slice(0,0)
    if active.size:
        v=slice(int(active[0]),int(active[-1])+1)
        def root(t):
            a=np.sqrt(t).astype(np.int64)
            assert a.min()>=0 and a.max()<10**9 and np.all(a*a<=t) and np.all(t<(a+1)**2)
            return a
        w,idx,b=ang
        s=np.maximum(l[v],root(40000*r[v]*j)*idx[:-1]//b)
        t=np.maximum(h[v],((root(40000*(r[v]+1)*j1)+1)*idx[1:]+b-1)//b)
    out=[]
    for J in (j,j1):
        total=0
        for k in (0,1):
            Y0=y+J-j+k
            q=ex[j:j+len(y)]*(m+J-j+k)//m
            base=100*L*m+100*F0*Y0
            # w(A) is affine in max(|y|, 2U sqrt(vx)).
            def val(sl,M):
                W=base[sl]+B*M
                num=W+20*c*J-G*Y0[sl]
                den=W-20*d*J+q[sl]
                assert np.max(np.abs(num))<=10**9 and den.min()>0
                return (num*num//den)//(4*m)+1
            z=val(slice(None),100*np.abs(Y0))
            if active.size:
                z1=np.maximum(val(v,s),val(v,t))
                assert z1.max()<=10**10
                z[v]=(w.T@z1)[0]//U+1
            assert z.min()>0 and int(z.max()) * int(rad[k].sum())<2**63
            total+=int(rad[k]@z)
        out.append(F(total,R*G))
    return out


def checkrow(n,args,m,b,z,show=False):
    c0,h0,d0,L,B,F0,K=args
    assert 10<=n<=100 and 1200<=c0<=5000 and 460<=h0<=600
    assert 16<=m<=128 and m%2==0 and 1<=b<=128
    assert 0<=d0<=70 and 20<=L<=50 and 80<=B<=95 and -10<=F0<=0 and 20<=K<=50
    d,h,p=F(d0,1000),F(h0,1000),F(n,2)
    c=F(c0,1000)

    assert 0<z<1 and (1-d+z/2)**2<=4*c*z
    C=upper_sqrt(F("6.2832")*p)*12*p/(12*p-1)
    low=F(L+K,100)-2*d*p
    assert F(B,100)>=abs(F(F0+K,100)-2*d)
    assert low>=F(".04") and p*(1-z)>F(K,100)
    tail=up(C*F(16**2*24**2)*F(5,4)*exp_minus(24))
    rad=radial(n,m)
    ang=angles(n,b)
    ang2=angles(n,10)
    ang3=angles(n,1)
    ex=exptab(n,m,K)
    limit=F(0)
    e=F(1)
    small=down(exp_bounds((1-h)/m)[0],10**18)
    j=0
    pos=0
    while j<H*m:
        dj=1 if j<2*m else m//6 if j<4*m else m//3
        dj=min(dj,H*m-j)
        vals=middle_cell(j,j+dj,n,m,args,rad,ang if j<2*m else ang2 if j<6*m else ang3,ex)
        for j0,val in zip((j,j+dj),vals):
            den=e*(1+h*F(j0,m)/HEAT_Q+(1+h*F(j,m)/HEAT_Q)*(1-h)*F(j0-j,m))
            num=val+tail
            if num/den>limit:
                limit=num/den
                pos=j0/m
        e=down(e*small**dj,10**18)
        j+=dj
    # x >= H, use b+q >= low and |numerator|<=1+2.1*(v+p)+(2.1+2c)x.
    x=F(H)
    tail2=C*((1+F('2.1')*(2*p+x)+2*c*x)**2+F('2.1')**2*p)/(4*low)
    assert (1-h)*x>=2
    if show:print('argmax',pos,'vs tail',float(tail2/(e*(1+h*x/HEAT_Q)*limit)),flush=True)
    limit=max(limit,tail2/(e*(1+h*x/HEAT_Q)))
    ratio=up(limit/(p*(1-z)-F(K,100)),10**8)

    return ratio


def records():
    return csv.DictReader(StringIO(MIDDLE_CSV))


def verify_middle():
    rows=list(records())
    assert [int(row['n']) for row in rows]==list(range(12,89))
    for row in rows:
        n=int(row["n"])
        if n==27:
            assert [F(t) for t in list(row.values())[1:-2]]==list(map(F,
                ('2.365','.566','.0335','.616','.231','-.066','.295','60','60','.110339193')))
            r=check_27()
        else:
            coeff=[F(row[k])*s for k,s in zip(
                ("c","h","delta","lambda","alpha","beta","kappa"),[1000]*3+[100]*4)]
            assert all(u.denominator==1 for u in coeff)
            z=F(row["z_upper"])
            r=checkrow(n,tuple(map(int,coeff)),int(row["mesh"]),int(row["bins"]),z)
        assert r==F(row["ratio_upper"]) and r>=1
        d=F(row["deficit_upper"])
        assert 0<d<1 and r*r*(1-d)**n<1
        print("PASS middle",n,flush=True)


# Clipped linear weight in dimension 27

U27=10**8
G27=10**5
N27=27
P27=F(N27,2)
S27=100


def weights_27(b):
    def moment(j,i):
        return sum(F(comb(12,q)*(-1)**q,2*q+i+1)*F(j,b)**(2*q+i+1) for q in range(13))
    norm=moment(b,0)
    a=[moment(j,0) for j in range(b+1)]
    v=[moment(j,1) for j in range(b+1)]
    w=[]
    for j in range(b):
        m=(a[j+1]-a[j])/norm
        r=b*(v[j+1]-v[j])/norm-j*m
        w.append((ceil(U27*(m-r)),ceil(U27*r)))
    assert U27<=sum(map(sum,w))<2*U27 and min(map(min,w))>0
    return np.array(w,dtype=np.int64)


def root_27(t):
    a=np.sqrt(t).astype(np.int64)
    assert a.min()>=0 and a.max()<10**9 and np.all(a*a<=t) and np.all(t<(a+1)**2)
    return a


def exptab_27(m):
    high=exp_bounds(P27,180)[1]
    u=2**208
    v=u*high.denominator//high.numerator
    z=int(u*exp_bounds(F(1,m))[0])
    vals=[]
    for _ in range((N27//2+25+H)*m):
        vals.append(min(10**13,m*G27*295*v//(1000*u)))
        v=v*z//u
    return np.array(vals,dtype=np.int64)


def cell_27(j,j1,m,rad,ex,w):
    # x vertices j/(m*S) to j1/(m*S).
    b=len(w)
    r=np.arange(len(rad[0]),dtype=np.int64)[:,None]
    jl=j//S27
    Yc=((2*r+1-N27*m)*S27+j+j1)*G27//(2*S27)
    # Integer units are 1/(m G) for all affine forms. Here m=60,
    # r<2250 and j1<=132000, so all square roots below have
    # arguments less than 3*10**17. Widths are at most 1/6.
    A=10**6
    # tangent u*(A0 v + x/A0), A0 approx sqrt(xcenter/vcenter)
    T=root_27(A*A*(j+j1)//(S27*(2*r+1)))
    assert T.min()>0
    Z=(A*A+T-1)//T
    u=np.arange(b,dtype=np.int64)[None,:]
    spots=(0,6*m*G27//10,-6*m*G27//10)
    center=root_27((2*r+1)*(j+j1)*(G27**2//S27))
    # A single affine branch for each maximum on this entire cell.
    select=[(2*u+1)*center>2*b*abs(Yc-s) for s in spots]
    factor=(462,725,725)
    out=[]
    for J in (j,j1):
        X=G27*J//S27
        total=0
        for k in (0,1):
            v=r+k
            Y=(v-N27*m//2)*G27+X
            q=ex[jl:jl+len(Y),None]*(m*S27+J-S27*jl+k*S27)//(m*S27)
            upper=((v*T*S27+Z*J)*G27+A*S27-1)//(A*S27)
            lower=root_27(4*v*J*(G27**2//S27))
            base=616*2000*m*G27//1000-132*Y-725*2*spots[1]
            def cost(W):
                num=W+4730*X//1000-Y
                den=W-67*X//1000+q
                assert np.max(np.abs(num))<=2500000000 and den.min()>0, (j,k,den.min(),den.argmin())
                return num*num//den//(4*m)+1
            ang=0
            for i in (0,1):
                low=lower*(u+i)//b
                high=(upper*(u+i)+b-1)//b
                wl=wh=base
                for a,s,sel in zip(factor,spots,select):
                    wl=wl+a*np.where(sel,low,np.where(Yc>=s,Y-s,s-Y))
                    wh=wh+a*np.maximum(high,abs(Y-s))
                # w(t) >= .616 + (2 delta - kappa)t everywhere.
                if j>=6*m*S27: wl=1232*m*G27-456*Y
                f=np.maximum(cost(wl//2000),cost((wh+1999)//2000))
                if int(f.max())*2*U27>=2**63:
                    ang=ang+f.astype(object)@w[:,i]
                else:
                    ang=ang+f@w[:,i]
            g=ang//U27+1
            assert g.max()<2**63
            g=g.astype(np.int64)
            assert g.min()>0
            if int(g.max()) * int(rad[k].sum())<2**63:
                total+=int(rad[k]@g)
            else:
                total+=int(rad[k].astype(object)@g)
        out.append(F(total,R*G27))
    return out


def check_27():
    m=b=60
    h=F(".566")
    c=F("2.365")
    d=F(".0335")
    z=F(".110339193")
    low=F(".616")+F(".295")-N27*d
    assert low==F(".0065") and 0<z<1 and (1-d+z/2)**2<=4*c*z
    slope=F(".231")
    assert slope >= abs(2*d-F(".295")+F(".066"))
    assert P27*(1-z)>F(".295")
    C=upper_sqrt(F("6.2832")*P27)*12*P27/(12*P27-1)
    tail=up(C*F(16**2*24**2)*F(5,4)*exp_minus(24))
    rad=radial(N27,m)
    ex=exptab_27(m)
    tabs=[weights_27(l) for l in (b,12,4)]
    limit=F(0)
    e=F(1)
    small=down(exp_bounds((1-h)/(m*S27))[0],10**18)
    j=0
    while j<H*m*S27:
        dj=10 if j<S27 else S27 if j<2*m*S27 else m*S27//12 if j<4*m*S27 else m*S27//6
        dj=min(dj,H*m*S27-j)
        vals=cell_27(j,j+dj,m,rad,ex,tabs[0] if j<2*m*S27 else tabs[1] if j<6*m*S27 else tabs[2])
        for j0,val in zip((j,j+dj),vals):
            den=e*(1+h*F(j0,m*S27)/HEAT_Q+(1+h*F(j,m*S27)/HEAT_Q)*(1-h)*F(j0-j,m*S27))
            limit=max(limit,(val+tail)/den)
        e=down(e*small**dj,10**18)
        j+=dj
    x=F(H)
    assert x>=P27 and low+F(".295")*(x-P27)**2/2>F(".04")
    tail2=C*((1+F('2.1')*(2*P27+x)+2*c*x)**2+F('2.1')**2*P27)/(4*F(".04"))
    limit=max(limit,tail2/(e*(1+h*x/HEAT_Q)))
    ratio=up(limit/(P27*(1-z)-F(".295")),10**8)
    assert ratio==F("1.14507204") and ratio**2*(1-F(".0099844546"))**N27<1
    return ratio


# Projection estimate and the joint heat inequality

M = F(13, 6)
r = 4*(M-1)/M**2
h = F(7, 4)
a, b = 1-2/M, 4/M-1
pi_lo, pi_hi = F("3.14159"), F("3.14160")


def upper(x, d=10**12):
    return F(-(-x.numerator*d//x.denominator), d)


def negexp(x):
    return upper(1/exp_bounds(x)[0])


def integrals(t):
    # A convex trapezoid rule on both sides of h, then the exponential tail.
    step, end, scale = 64, 160, 1 << 144
    rate = upper(1/exp_bounds(t/step)[0], scale)*scale
    assert rate.denominator == 1
    z, total = scale, 0
    for i in range(step*end+1):
        d = max(i+int(h*step), 2*i)
        total += (1 if i in (0, step*end) else 2)*(-(-z//d))
        if i < step*end:
            z = -(-z*rate.numerator//scale)
    P = upper(F(total, 2*scale)+F(z, scale)/(2*t*end))
    # Integral of t^k/(1+t) on [0,1]. Alternating recurrence from log 2.
    low, high = F(".69314718055994530"), F(".69314718055994531")
    assert exp_bounds(low)[1] < 2 < exp_bounds(high)[0]
    Q = F(0)
    for k in range(15):
        term = (F(1,2)-k*(low if k%2==0 else high))/(k+1)
        Q += (-t*h)**k * term/factorial(k)
        high, low = 1/F(k+1)-low, 1/F(k+1)-high
    return P, upper(h*Q*upper_sqrt(1/pi_lo))


@lru_cache(None)
def constants():
    P1, Q1 = integrals(a)
    P2, Q2 = integrals(b)
    T = 1/(2*b)+(h/b+(1+negexp(b*h))/b**2)/(12*M)
    return M*(P1+P2)+T, M*(Q1+Q2)


def bern_scaled(poly, length=F(1)):
    n = len(poly)-1
    return [sum(F(comb(i,j),comb(n,j))*poly[j]*length**j
                for j in range(i+1)) for i in range(n+1)]


def split_projection(poly):
    L, R = [poly[0]], [poly[-1]]
    while len(poly) > 1:
        poly = [(a+b)/2 for a,b in zip(poly,poly[1:])]
        L.append(poly[0])
        R.append(poly[-1])
    return L, R[::-1]


def rectangle(matrix, depth=0):
    if min(map(min,matrix)) >= 0:
        return 1
    assert depth < 28
    cells = 0
    for group in zip(*(split_projection(row) for row in matrix)):
        cells += rectangle(list(zip(*group)), depth+1)
    return cells


q, T, lam, u = map(F, (".50342", ".4", "3", ".03"))
K0 = F(21)
b_n = [1, F("-1.3")]


def heat_constant():
    assert M == F(13,6) and r == F(168,169)
    J0,J1 = F(5), F(2)
    assert constants()[0] < J0 and constants()[1] < J1
    assert exp_bounds(2*(M-1))[0]*(2*M-1)*u > 1
    assert F("1.78")**2 > pi_hi*F(384,383)**2
    # y=1/sqrt(n), 0<=y<=1/8. Polynomial majorants.
    assert 1/(1-F(3,64)) < F("1.1")
    assert F(9,4)/(1-F(21,256)) < F("2.5")
    R0, R1 = [1,0,F("1.1")], [1,0,F("2.5")]
    L = times([(M-1)*r], [0,F("1.78"),F(2)])
    H = [0,0,(M-1)**2*r**2]
    g = M/(M-1)
    C0, C1 = g+(g*g-1)/M, g*g+2*(g**3-1)/M
    B = minus([K0],times(b_n,[lam*C0],R0))
    assert min(bern_scaled(B,F(1,8))) > 11
    d, delta, w = r-T, 1-r, r-(1-1/M**2)
    A = 4*g
    assert d > w > 0 and 11*T/q > A*u*F("1.02")
    # Coefficients in t=sqrt(x). Each entry is a polynomial in y.
    order = 3
    P = [[F(0)] for _ in range(2*order+1)]
    for j in range(order+1):
        c = (d/(j+1)+T/q)*d**j/factorial(j)
        P[2*j] = minus(times(B,[c]), times(b_n,R0,[A*u*w**j/factorial(j)]))
    P[0] = minus(P[0],plus(times([K0],L),times(b_n,R0,[0,0,8*lam*C1/M**2])))
    P[2] = minus(P[2],plus(times([K0],H),times(b_n,R0,[0,0,16*lam*C0/M**4])))
    for j, e in enumerate((1,-delta,delta**2/2)):
        P[2*j] = minus(P[2*j],times(b_n,R0,[e*A*(1-u)]))
        P[2*j+1] = minus(P[2*j+1],times(b_n,R1,[e*8*J1/lam]))
        P[2*j+2] = minus(P[2*j+2],times(b_n,R0,[e*8*J0/lam]))
    # t=z/(1-z). Multiplication by (1-z)^6 gives Bernstein coefficients.
    degree = max(map(len,P))-1
    assert degree == 5
    matrix = [[a/comb(2*order,j) for a in bern_scaled(row+[0]*(degree+1-len(row)),F(1,8))]
              for j,row in enumerate(P)]
    count = rectangle(list(zip(*matrix)))
    assert count == 7
    # u=(n-9)^2/n, A=u+16/5. For n>=80 we have A>=4n/5.
    assert F(71**2,80)>63 and F(80,5)>18-F(16,5)
    assert 81+45/M**2<91
    assert K0*M==F("45.5")
    # Compare the residual at x=11 with the global lower tangent
    # plus the quadratic remainder obtained from its second derivative.
    a,b=48-K0*M,48*F("1.3")
    c,d=K0*(F("14.8")*M-12),91*K0*M
    assert (a,b,c,d)==tuple(map(F,("2.5","62.4","421.4","4140.5")))
    assert 2*a-6*d/80**2>1
    assert a*121-b*11+c-d/121>3 and abs(2*a*11-b+2*d/11**3)<2
    assert (F(16,5)-3)*63 > F(16,5)*F(14,5)
    print("Joint heat inequality:", count, "Bernstein rectangles")


# Moving spectral window and terminal estimate

WINDOW_N = 75_000_000_000
ROOT = 193000
H_MAX = F(2, 10**10)  # Upper bound for the small width parameter h.
C = F(".191")
A1 = F(".056")
PI_LO, PI_HI = F("3.14159"), F("3.142")


def check_schur():
    # Lower bound the normalizing integral using the expansion about 1+t^a = 2.
    b, j2, j4, mass = F(1), F(1), F(1), F(0)
    for k in range(18):
        mass += b*(j2+2*j4)
        b *= (F(3,4)+k)/(2*k+2)
        j2 *= F(2*k+2, 2*k+3)
        j4 *= F(4*k+4, 4*k+5)
    assert (2*mass*F(".191"))**4 > 8

    # Upper bound (2/pi) times the integral of F(u)(1+6z+8z^2)/u.
    # Left-endpoint sum of a positive decreasing function.
    unit = 10**18
    terms = [F((-1)**k, factorial(k)*1000**k) for k in range(9)]
    elo = int(unit*sum(terms[:-1]))
    ehi = int(unit*sum(terms))+1
    vlo = vhi = unit
    total = 15*10**11
    for j in range(1,10000):
        vlo = vlo*elo//unit
        vhi = (vhi*ehi+unit-1)//unit
        assert 0 < vlo <= vhi < unit
        a, b = F(vlo,unit), F(vhi,unit)
        f = b*(1-a*a)/(1+a*a)**2
        z = b*b/(1+a**4)
        integrand = 500*f*(1+6*z+8*z*z)/j
        total += int(10**12*integrand)+1
    norm = 2/PI_LO*(F(total,500*10**12)+F(".6")*exp_minus(10))
    assert norm < F("1.223")
    assert exp_bounds(F(".344"))[0] > F("1.17")/F(".83")
    cosh = (exp_upper(F(".172"))+exp_minus(F(".172")))/2
    assert F("1.025")**2 > F("1.05") and F(".925")**2 < F(".95")**3
    assert 4*cosh**3*F("1.223")+4*F(".05")*F("1.025")/F(".925") < F("5.34")
    print(f"PASS density and Fourier norm < {int(10**8*norm)+1}/10^8")


def check_threshold():
    lo, hi = pi()
    assert PI_LO < lo < hi < PI_HI
    assert 2*ROOT**2 < WINDOW_N
    assert (7*F("21.35"))**5 < WINDOW_N < (7*22)**5
    assert 2*exp_upper(F("24.3")) < WINDOW_N < 2*exp_bounds(F("24.4"))[0]
    assert F("21.35")+F("24.3")/7-F(7,4)>23
    assert 22+F("24.4")/7-F(7,4)<24
    assert exp_minus(23) < H_MAX
    # L>S gives L'/L<1/2 and 4L'>1 in log n.
    assert F("24.3")/7>F(7,4) and 2*(F(1,5)+F(1,7*20))<1
    assert 4*(4+F(1,7))>1
    assert 2*PI_HI*exp_upper(F(1,3*WINDOW_N)) < F("2.51")**2

    # Gaussian commutator, angular moment and local density bounds.
    assert F(".71")**2 > F(".50342") and F("1.64")**2 < exp_bounds(1)[0]
    assert 2*F("2.51")*(F(".71")+F(".2")/F("1.64"))**2 < F("1.52")**3
    assert (1+F(18,WINDOW_N))**9 < F("1.2") and exp_upper(F(18,WINDOW_N)) < F("1.14")
    for factor, density, limit in [(2,1,6), (F("4.8"),F("1.14"),16)]:
        norm = upper_sqrt(factor*F("1.1")*F("1.44"))+upper_sqrt(F(".4"))
        assert density*norm**2 < limit
    assert 1+F("2.1")*F(".4")+F("1.1")*F(".44") < F("2.4")

    # Mismatch on |r| >= 8, h <= |r| <= 8, and |r| <= h.
    u = F(".694")
    assert exp_bounds(u)[0] > 2 and exp_bounds(F("2.08"))[0] > 8
    b = exp_bounds(4)[0]
    assert 8*b/(b-1)**2 + u*(b+1)/(b-1) < F(".88")
    assert 4*(1+u) < F("6.78") and 8*u < F("5.56")
    assert exp_upper(H_MAX) < F("1.11")
    assert F("1.5")*exp_upper(H_MAX)+u*F("1.11") < 3
    assert 3*F("1.4")*F("1.14")*exp_upper(H_MAX)+8 < 40
    assert F("2.51")*(F(".88")*6+F("2.88")+u*F("3.8")) + (
        32*(F("6.78")*F("26.08")+F("5.56"))/ROOT) < 29

    # Rank, coordinate energy, and the Hilbert--Schmidt pairing.
    assert 4*F("1.52")**3 < F("2.42")**3 and F(".036")**6*WINDOW_N > 2
    assert 1+F(29,ROOT)+80*H_MAX**2/WINDOW_N+F("2.42")*F(".036")*F("1.2") < F(".999")*F("1.2")
    assert F("1.2")/F(".83")**2 < F("1.83")
    assert F("1.1")/F(".83") < exp_bounds(1)[0]
    assert 4*u/WINDOW_N < F(".001")
    assert (F("5.34")*C)**2*F("1.17")**6*F("1.83")*(1+F(4,WINDOW_N)) < (4*F(".62"))**2


def check_windows():
    # On each side of 1 only half the mass contributes.
    assert 108*F(".17")**2 > 3 and 108*F(".12")**2 > F("1.5")
    assert (F("2.57")-F(".12"))**2 > 6
    assert min(1-F(".95")**2,F("1.05")**2-1) >= F(".097")
    assert min(1-F(".83")**2,F("1.17")**2-1) >= F(".31")
    assert 8*min(F(".83")**2-F(".5"),F("1.5")-F("1.17")**2) > 1
    # Maxima of sqrt(v)/(1+v^2)^(7/4) and v/(1+v^2)^(7/4).
    assert F(1,6)/F(7,6)**7 < F(".5")**4
    assert F(2,5)**2/F(7,5)**7 < F(".36")**4
    lip = F(".75")*C/F(".097")**2 + 8*C/F(".31")
    assert F("2.57")**4/12*lip+F("2.57")**2*C/F(".097") < 108
    assert 108*F(".05") > F("2.17")*F("2.34")
    assert 108*F(".011") > F("2.34")/2
    assert F("2.34")**2*C/(F(".05")-F("2.34")*F(".011")) < 108
    assert F("2.34")**4/12*F("1.5")*C*F(".36")/A1**2+F("2.34")**2*C/A1 < 108
    assert 29+108*F("1.52")**3/2 < 220


def check_interpolation():
    assert F(17,3)>F(1,20) and (F(17,3)*20-2)/F("1.38") > 30
    assert 2/PI_LO/(1-(PI_HI/(4*30))**2/6) < F(".638")
    assert 8*F(".638") < F("5.11")
    assert (exp_upper(F(".69"))+exp_minus(F(".69")))/2 < F("1.248")
    assert 500*exp_minus(F(".992")) < 200
    assert 7*exp_bounds(1)[0] > 19 and exp_bounds(7)[0] > 1000
    # 2Z+8.5 = (17/3)S - 2 - log(S/20), A = (17/3)S + 12 + 2log(S/20).
    p=F(34,3)/F("1.38")
    assert 2+F("5.11")-4/F("1.38")<p*F(".52")
    assert p*(1+F(".52")/20)<F("8.44")
    assert F(17,3)+F(12,20)<F("6.27")
    assert 1+F(".64")*F(".4")<F("1.26")
    remainder = F("5.02")*(800*exp_minus(F("8.5"))+
        (F("8.44")*F("1.26"))**2*F("12.54")*20**3*exp_minus(F(45,2)))
    assert remainder < F(".85")
    # Weighted AM-GM with weights (2,2,1)/5.
    assert 2/(p*F("1.38"))==F(3,17)
    assert 2*F(".52")+F(36,17)<F(7,2)
    speed = (F("5.34")*p*F(7,3)/(4*F("1.999")*F(".999")))**2*F(34,3*7**5)*(1+F(4,WINDOW_N))
    assert speed*7**5 < F("43.2")**2
    assert 6**5 < 9*F("43.2")**2 < 7**5


def check_endpoints():
    gamma, width, last, avg = F(".64"), F(".02"), F(".398"), F(".376")
    inc = exp_upper(gamma/3)-1
    assert width+(width+1/gamma)*inc < last
    assert (width/2+1/gamma)*inc < avg
    assert 1+2*last/width == F("40.8")
    flow = F("1.001")*(2*avg+last**2/4)
    assert flow+F("40.8")*220/ROOT < F(".84")
    assert F("40.8")*80*H_MAX/WINDOW_N < F(".001")
    assert F(1,10)<F(5,28)
    assert (F(".62")/A1*exp_minus(F(5,28)*F("24.3")-F(7,24)))**2*F(22,20) < F(".23")**2

    # The core mass and the tail bounds use (n/2)h^4, decreasing in n.
    assert (1+F(".7")*H_MAX)*(1-H_MAX/4) > 1+F(".449")*H_MAX
    assert (8*C)**6*A1**3*WINDOW_N*H_MAX**4 < 2*F(".001")**6
    assert F(".999")**2*(1-H_MAX/4)**2*(1-width-width**2/12) > F(".977")
    assert F(".999")*(F(".449")-H_MAX) > F(".448")
    assert (4*C*F("1.52"))**2*A1 < F(".275")**2
    assert ((4*C)**2*A1*F("1.001")*F("1.52"))**6*WINDOW_N*H_MAX**4 < 2*F(".001")**12

    r = F(5,2)
    tangent = [(2,".23","1.582"),(3,".275","1.358"),(6,".001","1.165")]
    assert all(F(b)**k > r for k,_,b in tangent)
    assert sum(F(a)*F(b)/k/r for k,a,b in tangent) < F(1,8)
    assert sum(F(a)*F(b)*(1-F(1,k)) for k,a,b in tangent) < F(".44")
    assert F(".84")+F(1,8)+F(29,ROOT) < F(".966") < F(".977")
    assert F(".441")+80*H_MAX/WINDOW_N < F(".442") < F(".448")
    assert 2*(F("1.4")*exp_upper(F(7,4)))**7 < 9**7


def check_window():
    check_threshold()
    check_schur()
    check_windows()
    check_interpolation()
    check_endpoints()
    print("PASS n>=7.5e10, 9*n^(-8/7)*exp(-n^(1/5)/7), vT<1/3, terminal kappa<.398")


# Assembly of the parameter set and the bounds

def fixed(x):
    return F(x),F(x)


def subtract(I,J):
    return I[0]-J[1],I[1]-J[0]


def multiply(I,J):
    return min(x*y for x in I for y in J),max(x*y for x in I for y in J)


def divide(I,J):
    assert J[0]>0
    return multiply(I,(1/J[1],1/J[0]))


def root(n,k):
    l,h=ln(n)
    return ex(l/k)[0],ex(h/k)[1]


def pair(i,j,k,L):
    # Points have coordinates (log(n)/n^(1/k), -log(d_n)/n^(1/k)).
    # Index i must have smaller first coordinate.
    def point(n):
        r=root(n,k)
        return divide(ln(n),r),divide(L[n],r)
    x,y=point(i)
    u,v=point(j)
    a=divide(subtract(v,y),subtract(u,x))
    b=subtract(y,multiply(a,x))
    assert b[0]>0
    return a,b,k


def value(n,triple):
    a,b,k=triple
    lo,hi=multiply(a,ln(n))
    low,high=multiply(b,root(n,k))
    return lo+low,hi+high


def paired_rates(d):
    L={i:subtract(fixed(0),ln(d[i])) for i in range(2,89)}
    # A supporting line for each disjoint pair of consecutive dimensions.
    chords=[pair(i,i+1,10,L) for i in range(2,11)]
    assert all(u[0][1]<v[0][0] for u,v in zip(chords,chords[1:]))
    low=chords[::2]
    a=fixed(F(4,3))
    beta=divide(subtract(L[12],multiply(a,ln(12))),root(12,5))
    assert 0<beta[0]<beta[1]<F(1,12)
    mid=a,beta,5
    last=fixed(1),fixed(F(1,7)),5
    triples=low+[mid,last]
    extra=a,fixed(F(1,12)),5
    for n in range(2,89):
        assert (n-9)**2*d[n]<12
        for j,rate in enumerate(triples):
            if (n<=11 and j==(n-2)//2) or (n==12 and rate==mid):
                continue  # Equal by construction.
            assert value(n,rate)[1]<L[n][0],(n,j)
        if n>=28:
            assert value(n,extra)[1]<L[n][0],n
    assert d[27]<F(1,100)
    assert value(27,extra)[1]<ln(100)[0]
    assert value(28,extra)[0]>ln(100)[1]
    assert max(d[n] for n in range(2,13))==d[4]==F('0.05634477')
    assert d[12]==F('0.0338476705')
    assert all(d[n]<F('.05') for n in (2,*range(7,13)))
    assert all(d[n]>F('.05') for n in range(3,7))
    # Convexity in log n reduces the intermediate interval to its endpoints.
    for n in (89,WINDOW_N):
        assert max(value(n,c)[1] for c in triples+[extra])<2*ln(n-9)[0]-ln(12)[1]
    # The last exponential dominates beyond T. Check orders 0, 1 and 2
    # in log n there. The normalized second derivative is nondecreasing.
    assert 9**7<WINDOW_N
    for rate in low+[mid,extra]:
        a,b,k=rate
        assert k>=5 and b[0]>0
        assert value(WINDOW_N,rate)[1]<value(WINDOW_N,last)[0]
        power=b[1]*root(WINDOW_N,k)[1]
        assert a[1]+power/k<1+root(WINDOW_N,5)[0]/35
        assert power/k**2<root(WINDOW_N,5)[0]/175
    print("PASS parameter set, uniform bound, quadratic estimate and 0.99 from dimension 27")


def verify(quick):
    assert pi()[0]>=F("3.141592653589793238")
    if not quick:
        print("PASS heat inequality on",heat(),"intervals")
        heat_constant()
        check_window()
        verify_middle()
    d={int(row['n']):F(row['deficit_upper']) for row in records()}
    assert set(d)==set(range(12,89))
    rows=list(csv.DictReader(StringIO(BOUNDS_CSV)))
    assert [int(row["n"]) for row in rows]==list(range(2,11))
    assert min(F(row['certificate_lower']) for row in rows)==F('.94365523')
    for row in rows:
        n=int(row['n'])
        c=F(row["certificate_lower"])
        if not quick:
            result=certify_plane() if n==2 else (certify_sections if n<=8 else certify_upper)(n)
            assert c==F(result,10**7 if n==2 else 10**8)
        d[n]=1-c
        assert F(row['formula_lower'])==c
    if not quick:
        assert certify_sections(11)==96262976
    d[11]=1-F(96262976,10**8)
    paired_rates(d)
    print('PASS', 'table assembly only' if quick else 'all numerical certificates')


# Data for the numerical certificates


BOUNDS_CSV = """n,formula_lower,certificate_lower
2,0.95688170,0.95688170
3,0.94488608,0.94488608
4,0.94365523,0.94365523
5,0.94552898,0.94552898
6,0.94849548,0.94849548
7,0.95165324,0.95165324
8,0.95479939,0.95479939
9,0.95766580,0.95766580
10,0.96027821,0.96027821
"""


MIDDLE_CSV = """n,c,h,delta,lambda,alpha,beta,kappa,mesh,bins,z_upper,ratio_upper,deficit_upper
12,1.701,0.565,0.050,0.440,0.810,-0.090,0.200,128,128,0.155196704,1.22949387,0.0338476705
13,1.752,0.565,0.046,0.440,0.810,-0.090,0.200,72,64,0.151278042,1.22067709,0.0302120111
14,1.803,0.565,0.042,0.440,0.810,-0.090,0.200,56,48,0.147619424,1.21358481,0.0272752166
15,1.851,0.565,0.040,0.440,0.810,-0.090,0.200,56,48,0.143819211,1.20655144,0.0247247097
16,1.916,0.575,0.038,0.400,0.870,-0.070,0.250,56,48,0.138803433,1.19882203,0.0224124533
17,1.946,0.575,0.034,0.400,0.870,-0.070,0.250,36,36,0.137560388,1.19575012,0.0208125664
18,1.992,0.575,0.032,0.400,0.870,-0.070,0.250,36,36,0.134506718,1.18935171,0.0190831639
19,2.036,0.575,0.030,0.400,0.870,-0.070,0.250,36,36,0.131759148,1.18366723,0.0175926152
20,2.079,0.575,0.029,0.400,0.870,-0.070,0.250,36,36,0.128930810,1.17810603,0.0162572107
21,2.184,0.535,0.029,0.300,0.930,-0.070,0.400,44,42,0.121900313,1.17511433,0.0152506506
22,2.226,0.535,0.028,0.300,0.930,-0.070,0.400,44,42,0.119560983,1.17018514,0.0141858712
23,2.266,0.535,0.026,0.300,0.930,-0.070,0.400,44,42,0.117693318,1.16609467,0.0132728913
24,2.306,0.535,0.025,0.300,0.930,-0.070,0.400,44,42,0.115646569,1.16191657,0.0124280311
25,2.344,0.535,0.024,0.300,0.930,-0.070,0.400,44,42,0.113787250,1.15813235,0.0116759936
26,2.382,0.535,0.023,0.300,0.930,-0.070,0.400,44,42,0.111994469,1.15456382,0.0109946985
27,2.365,0.566,0.0335,0.616,0.231,-0.066,0.295,60,60,0.110339193,1.14507204,0.0099844546
28,2.424,0.535,0.022,0.300,0.930,-0.070,0.400,44,42,0.110061066,1.14993676,0.0099294422
29,2.459,0.535,0.021,0.300,0.930,-0.070,0.400,44,42,0.108545392,1.14701420,0.0094148634
30,2.493,0.535,0.020,0.300,0.930,-0.070,0.400,44,42,0.107125107,1.14429382,0.0089455944
31,2.527,0.535,0.020,0.300,0.930,-0.070,0.400,20,22,0.105519677,1.14319605,0.0085968913
32,2.560,0.535,0.019,0.300,0.930,-0.070,0.400,20,22,0.104231240,1.14072694,0.0081953416
33,2.592,0.535,0.018,0.300,0.930,-0.070,0.400,20,22,0.103023383,1.13842396,0.0078264741
34,2.624,0.535,0.018,0.300,0.930,-0.070,0.400,20,22,0.101629827,1.13592776,0.0074690102
35,2.655,0.535,0.017,0.300,0.930,-0.070,0.400,20,22,0.100530832,1.13386640,0.0071533429
36,2.686,0.535,0.017,0.300,0.930,-0.070,0.400,20,22,0.099247159,1.13160916,0.0068453883
37,2.716,0.535,0.016,0.300,0.930,-0.070,0.400,20,22,0.098245858,1.12976879,0.0065735963
38,2.746,0.535,0.016,0.300,0.930,-0.070,0.400,20,22,0.097061123,1.12770414,0.0063055013
39,2.775,0.535,0.015,0.300,0.930,-0.070,0.400,20,22,0.096147911,1.12604556,0.0060693015
40,2.804,0.535,0.015,0.300,0.930,-0.070,0.400,20,22,0.095052660,1.12417293,0.0058352879
41,2.833,0.535,0.015,0.300,0.930,-0.070,0.400,20,22,0.093982137,1.12236200,0.0056151706
42,2.861,0.535,0.014,0.300,0.930,-0.070,0.400,20,22,0.093169454,1.12090389,0.0054202764
43,2.888,0.535,0.014,0.300,0.930,-0.070,0.400,20,22,0.092212930,1.11929975,0.0052282972
44,2.915,0.535,0.014,0.300,0.930,-0.070,0.400,20,22,0.091275889,1.11772095,0.0050459421
45,2.942,0.535,0.013,0.300,0.930,-0.070,0.400,20,22,0.090549934,1.11645051,0.0048837895
46,2.969,0.535,0.013,0.300,0.930,-0.070,0.400,20,22,0.089648105,1.11496781,0.0047203690
47,2.995,0.535,0.013,0.300,0.930,-0.070,0.400,20,22,0.088796527,1.11356779,0.0045669477
48,3.021,0.535,0.012,0.300,0.930,-0.070,0.400,20,22,0.088147668,1.11243605,0.0044298364
49,3.046,0.535,0.012,0.300,0.930,-0.070,0.400,20,22,0.087357256,1.11115565,0.0042928248
50,3.071,0.535,0.012,0.300,0.930,-0.070,0.400,20,22,0.086580921,1.10988734,0.0041616569
51,3.096,0.535,0.012,0.300,0.930,-0.070,0.400,20,22,0.085818288,1.10867090,0.0040373930
52,3.121,0.535,0.011,0.300,0.930,-0.070,0.400,20,22,0.085249053,1.10769537,0.0039261807
53,3.145,0.535,0.011,0.300,0.930,-0.070,0.400,20,22,0.084540401,1.10656183,0.0038137567
54,3.169,0.535,0.011,0.300,0.930,-0.070,0.400,20,22,0.083843454,1.10545314,0.0037062754
55,3.193,0.535,0.011,0.300,0.930,-0.070,0.400,20,22,0.083157925,1.10468724,0.0036138998
56,3.216,0.535,0.011,0.300,0.930,-0.070,0.400,20,22,0.082511415,1.10382324,0.0035216355
57,3.240,0.535,0.010,0.300,0.930,-0.070,0.400,20,22,0.082020204,1.10255717,0.0034198298
58,3.263,0.535,0.010,0.300,0.930,-0.070,0.400,20,22,0.081392489,1.10187745,0.0033397726
59,3.285,0.535,0.010,0.300,0.930,-0.070,0.400,20,22,0.080801006,1.10096475,0.0032552611
60,3.308,0.535,0.010,0.300,0.930,-0.070,0.400,20,22,0.080191774,1.10016368,0.0031769087
61,3.330,0.535,0.010,0.300,0.930,-0.070,0.400,20,22,0.079617580,1.09942347,0.0031029114
62,3.352,0.535,0.010,0.300,0.930,-0.070,0.400,20,22,0.079051563,1.09876128,0.0030335649
63,3.374,0.535,0.009,0.300,0.930,-0.070,0.400,20,22,0.078658762,1.09765920,0.0029537218
64,3.396,0.535,0.009,0.300,0.930,-0.070,0.400,20,22,0.078107378,1.09686313,0.0028850306
65,3.417,0.535,0.009,0.300,0.930,-0.070,0.400,20,22,0.077588231,1.09611560,0.0028197911
66,3.439,0.535,0.009,0.300,0.930,-0.070,0.400,20,22,0.077051724,1.09577552,0.0027677492
67,3.460,0.535,0.009,0.300,0.930,-0.070,0.400,20,22,0.076546491,1.09489740,0.0027026298
68,3.496,0.535,0.009,0.300,0.930,-0.070,0.400,32,34,0.075695642,1.09216697,0.0025896931
69,3.501,0.535,0.008,0.300,0.930,-0.070,0.400,20,22,0.075737632,1.09305091,0.0025755989
70,3.522,0.535,0.008,0.300,0.930,-0.070,0.400,20,22,0.075250433,1.09265992,0.0025286553
71,3.542,0.535,0.008,0.300,0.930,-0.070,0.400,20,22,0.074792235,1.09173508,0.0024692914
72,3.562,0.535,0.008,0.300,0.930,-0.070,0.400,20,22,0.074339591,1.09114461,0.0024200462
73,3.597,0.535,0.008,0.300,0.930,-0.070,0.400,32,34,0.073560526,1.08894643,0.0023318156
74,3.617,0.535,0.008,0.300,0.930,-0.070,0.400,32,34,0.073122644,1.08830178,0.0022843730
75,3.637,0.535,0.008,0.300,0.930,-0.070,0.400,32,34,0.072689951,1.08766998,0.0022384983
76,3.656,0.535,0.008,0.300,0.930,-0.070,0.400,32,34,0.072283616,1.08706870,0.0021945572
77,3.676,0.535,0.008,0.300,0.930,-0.070,0.400,32,34,0.071860780,1.08645622,0.0021514805
78,3.695,0.535,0.007,0.300,0.930,-0.070,0.400,32,34,0.071613196,1.08605039,0.0021143674
79,3.714,0.535,0.007,0.300,0.930,-0.070,0.400,32,34,0.071219583,1.08547921,0.0020743409
80,3.733,0.535,0.007,0.300,0.930,-0.070,0.400,32,34,0.070830279,1.08491373,0.0020354376
81,3.752,0.535,0.007,0.300,0.930,-0.070,0.400,32,34,0.070445212,1.08435504,0.0019976411
82,3.771,0.535,0.007,0.300,0.930,-0.070,0.400,32,34,0.070064316,1.08380863,0.0019610345
83,3.789,0.535,0.007,0.300,0.930,-0.070,0.400,32,34,0.069707251,1.08329020,0.0019259237
84,3.807,0.535,0.007,0.300,0.930,-0.070,0.400,32,34,0.069353812,1.08278020,0.0018918273
85,3.826,0.535,0.007,0.300,0.930,-0.070,0.400,36,38,0.068984609,1.08215759,0.0018560829
86,3.844,0.535,0.007,0.300,0.930,-0.070,0.400,36,38,0.068638450,1.08166142,0.0018238747
87,3.862,0.535,0.007,0.300,0.930,-0.070,0.400,36,38,0.068295752,1.08117344,0.0017925748
88,3.880,0.535,0.007,0.300,0.930,-0.070,0.400,36,38,0.067956463,1.08068930,0.0017620613
"""


DATA = {
    "2": {
        "weight": 1000,
        "h": 0,
        "lower": 9568817,
        "grids": [
            {
                "step": 20,
                "Q": [
                    [11484293562, 407698737, 111347213, -13889583000, 283635994, 170042074, -2474790836, -82797235, 517186251, 3037358721, -217404413, 416617075, 2133108738, -73304742, 427050328],
                    [407698737, 187674873, 0, 72209, -67033396, -100580452, -368918320, 3596139, -23888081, -118178213, 10581661, 10279713, 73304742, 28253990, 29630194],
                    [111347213, 0, 275154367, -769093941, 97888263, -66785953, -180872328, -4487573, -92859599, 94310219, -41303987, -75735871, 427050328, -29630194, -60997418],
                    [-13889583000, 72209, -769093941, 28221261283, -272936196, 113772230, -12170513823, 96669428, -562745976, -5342533399, 92627541, 126106182, 3037358721, 118178213, 94310219],
                    [283635994, -67033396, 97888263, -272936196, 119477058, 0, -118425874, -46399302, -24971812, -92627541, -28117883, 12562456, 217404413, 10581661, 41303987],
                    [170042074, -100580452, -66785953, 113772230, 0, 249828666, -736017644, 29215828, -13801550, 126106182, -12562456, -81763915, 416617075, -10279713, -75735871],
                    [-2474790836, -368918320, -180872328, -12170513823, -118425874, -736017644, 29017281752, 0, 227339188, -12170513823, 118425874, -736017644, -2474790836, 368918320, -180872328],
                    [-82797235, 3596139, -4487573, 96669428, -46399302, 29215828, 0, 58592311, 0, -96669428, -46399302, -29215828, 82797235, 3596139, 4487573],
                    [517186251, -23888081, -92859599, -562745976, -24971812, -13801550, 227339188, 0, 236695191, -562745976, 24971812, -13801550, 517186251, 23888081, -92859599],
                    [3037358721, -118178213, 94310219, -5342533399, -92627541, 126106182, -12170513823, -96669428, -562745976, 28221261283, 272936196, 113772230, -13889583000, -72209, -769093941],
                    [-217404413, 10581661, -41303987, 92627541, -28117883, -12562456, 118425874, -46399302, 24971812, 272936196, 119477058, 0, -283635994, -67033396, -97888263],
                    [416617075, 10279713, -75735871, 126106182, 12562456, -81763915, -736017644, -29215828, -13801550, 113772230, 0, 249828666, 170042074, 100580452, -66785953],
                    [2133108738, 73304742, 427050328, 3037358721, 217404413, 416617075, -2474790836, 82797235, 517186251, -13889583000, -283635994, 170042074, 11484293562, -407698737, 113778318],
                    [-73304742, 28253990, -29630194, 118178213, 10581661, -10279713, 368918320, 3596139, 23888081, -72209, -67033396, 100580452, -407698737, 187674873, 0],
                    [427050328, 29630194, -60997418, 94310219, 41303987, -75735871, -180872328, 4487573, -92859599, -769093941, -97888263, -66785953, 113778318, 0, 275154367],
                ],
            },
            {
                "step": 40,
                "Q": [
                    [28606662, 5840488, 113781057, -38257008, -1594262, 167521, 20101934, 3828402, 2933621, -14923081, 504235, 699726, 6040261, 111950, 2449924],
                    [5840488, 13732407, 0, -7300957, -13702135, -8504743, 1363329, 2181647, -459558, -843617, 21719, -2523675, -111950, 2206766, 2395835],
                    [113781057, 0, 15972212, 2202651, 2847370, -5672959, 1729871, -1410585, -526127, -734044, 9406332, -10488642, 2449924, -2395835, 4072293],
                    [-38257008, -7300957, 2202651, 71377096, -2319905, 113792458, -52970282, 2572247, 1485509, 34671327, 1900052, 1722764, -14923081, 843617, -734044],
                    [-1594262, -13702135, 2847370, -2319905, 51639741, 0, 868192, -40897525, -30759288, -1900052, 2216572, 516404, -504235, 21719, -9406332],
                    [167521, -8504743, -5672959, 113792458, 0, 41223788, -814372, 29883156, -30094233, 1722764, -516404, 884725, 699726, 2523675, -10488642],
                    [20101934, 1363329, 1729871, -52970282, 868192, -814372, 66398016, 0, 227351305, -52970282, -868192, -814372, 20101934, -1363329, 1729871],
                    [3828402, 2181647, -1410585, 2572247, -40897525, 29883156, 0, 81174196, 0, -2572247, -40897525, -29883156, -3828402, 2181647, 1410585],
                    [2933621, -459558, -526127, 1485509, -30759288, -30094233, 227351305, 0, 64861799, 1485509, 30759288, -30094233, 2933621, 459558, -526127],
                    [-14923081, -843617, -734044, 34671327, -1900052, 1722764, -52970282, -2572247, 1485509, 71377096, 2319905, 113792458, -38257008, 7300957, 2202651],
                    [504235, 21719, 9406332, 1900052, 2216572, -516404, -868192, -40897525, 30759288, 2319905, 51639741, 0, 1594262, -13702135, -2847370],
                    [699726, -2523675, -10488642, 1722764, 516404, 884725, -814372, -29883156, -30094233, 113792458, 0, 41223788, 167521, 8504743, -5672959],
                    [6040261, -111950, 2449924, -14923081, -504235, 699726, 20101934, -3828402, 2933621, -38257008, 1594262, 167521, 28606662, -5840488, 113781057],
                    [111950, 2206766, -2395835, 843617, 21719, 2523675, -1363329, 2181647, 459558, 7300957, -13702135, 8504743, -5840488, 13732407, 0],
                    [2449924, 2395835, 4072293, -734044, -9406332, -10488642, 1729871, 1410585, -526127, 2202651, -2847370, -5672959, 113781057, 0, 15972212],
                ],
            },
            {
                "step": 60,
                "Q": [
                    [17582424, 1895489, 113793029, -8015723, 11033943, 4407346, -2143287, 3341180, 1296971, -292959, 4889997, 909262, -5936471, 1507803, 1055430],
                    [1895489, 29230283, 0, -4478290, -31703152, -23296585, 886186, 7179864, -5583536, -1432490, 6266212, 1383812, -1507803, -400861, 3461821],
                    [113793029, 0, 54972796, 7738936, -13057778, -3439306, 10698106, 24021101, -28471308, 3631228, 12268741, -13235592, 1055430, -3461821, 34293872],
                    [-8015723, -4478290, 7738936, 21961418, -8805982, 113798256, -4962077, 15673242, 12935234, -3648592, 802149, 3919296, -292959, 1432490, 3631228],
                    [11033943, -31703152, -13057778, -8805982, 169090849, 0, -25843719, -129596510, -100880896, -802149, 6255181, -34270047, -4889997, 6266212, -12268741],
                    [4407346, -23296585, -3439306, 113798256, 0, 147914247, 24872753, 71033346, -79747011, 3919296, 34270047, -62309679, 909262, -1383812, -13235592],
                    [-2143287, 886186, 10698106, -4962077, -25843719, 24872753, 27080923, 0, 227370456, -4962077, 25843719, 24872753, -2143287, -886186, 10698106],
                    [3341180, 7179864, 24021101, 15673242, -129596510, 71033346, 0, 247434690, 0, -15673242, -129596510, -71033346, -3341180, 7179864, -24021101],
                    [1296971, -5583536, -28471308, 12935234, -100880896, -79747011, 227370456, 0, 217459834, 12935234, 100880896, -79747011, 1296971, 5583536, -28471308],
                    [-292959, -1432490, 3631228, -3648592, -802149, 3919296, -4962077, -15673242, 12935234, 21961418, 8805982, 113798256, -8015723, 4478290, 7738936],
                    [4889997, 6266212, 12268741, 802149, 6255181, 34270047, 25843719, -129596510, 100880896, 8805982, 169090849, 0, -11033943, -31703152, 13057778],
                    [909262, 1383812, -13235592, 3919296, -34270047, -62309679, 24872753, -71033346, -79747011, 113798256, 0, 147914247, 4407346, 23296585, -3439306],
                    [-5936471, -1507803, 1055430, -292959, -4889997, 909262, -2143287, -3341180, 1296971, -8015723, -11033943, 4407346, 17582424, -1895489, 113793029],
                    [1507803, -400861, -3461821, 1432490, 6266212, -1383812, -886186, 7179864, 5583536, 4478290, -31703152, 23296585, -1895489, 29230283, 0],
                    [1055430, 3461821, 34293872, 3631228, -12268741, -13235592, 10698106, -24021101, -28471308, 7738936, 13057778, -3439306, 113793029, 0, 54972796],
                ],
            },
            {
                "step": 80,
                "Q": [
                    [32523712, 37629961, 113799024, -13869235, 957029, -18998482, -9535186, 14808126, 1519079, -12969438, 9149283, 6683216, 434826, 2936682, 14886675],
                    [37629961, 88627715, 0, -23854611, -35826630, -62850902, -4841849, 22628787, -7022557, -20811329, 20830066, 11681419, -2936682, 7438067, 38267627],
                    [113799024, 0, 131627150, 15677366, -19516306, -34853907, 18870584, 13129234, -57458382, 16785891, -6953904, 60526297, 14886675, -38267627, 90260978],
                    [-13869235, -23854611, 15677366, 124215423, 61682787, 113798853, -22351923, 55997103, 13742893, -61594977, 38949000, 21285262, -12969438, 20811329, 16785891],
                    [957029, -35826630, -19516306, 61682787, 176016359, 0, -41070199, -76043511, -93002824, -38949000, 29645678, -23173933, -9149283, 20830066, 6953904],
                    [-18998482, -62850902, -34853907, 113798853, 0, 199505952, 34165813, 52934542, -87675849, 21285262, 23173933, -84100162, 6683216, -11681419, 60526297],
                    [-9535186, -4841849, 18870584, -22351923, -41070199, 34165813, 85637798, 0, 227369903, -22351923, 41070199, 34165813, -9535186, 4841849, 18870584],
                    [14808126, 22628787, 13129234, 55997103, -76043511, 52934542, 0, 228182080, 0, -55997103, -76043511, -52934542, -14808126, 22628787, -13129234],
                    [1519079, -7022557, -57458382, 13742893, -93002824, -87675849, 227369903, 0, 233418311, 13742893, 93002824, -87675849, 1519079, 7022557, -57458382],
                    [-12969438, -20811329, 16785891, -61594977, -38949000, 21285262, -22351923, -55997103, 13742893, 124215423, -61682787, 113798853, -13869235, 23854611, 15677366],
                    [9149283, 20830066, -6953904, 38949000, 29645678, 23173933, 41070199, -76043511, 93002824, -61682787, 176016359, 0, -957029, -35826630, 19516306],
                    [6683216, 11681419, 60526297, 21285262, -23173933, -84100162, 34165813, -52934542, -87675849, 113798853, 0, 199505952, -18998482, 62850902, -34853907],
                    [434826, -2936682, 14886675, -12969438, -9149283, 6683216, -9535186, -14808126, 1519079, -13869235, -957029, -18998482, 32523712, -37629961, 113799024],
                    [2936682, 7438067, -38267627, 20811329, 20830066, -11681419, 4841849, 22628787, 7022557, 23854611, -35826630, 62850902, -37629961, 88627715, 0],
                    [14886675, 38267627, 90260978, 16785891, 6953904, 60526297, 18870584, -13129234, -57458382, 15677366, 19516306, -34853907, 113799024, 0, 131627150],
                ],
            },
            {
                "step": 100,
                "Q": [
                    [19228297, 19571873, 113799847, -14224874, 1086809, -2936314, -12222966, 4284457, 3955028, 10100269, 1927258, 6043089, -4047220, -1193085, 814975],
                    [19571873, 68905052, 0, -16928428, -22536314, -51451282, -12772880, 12392085, -534591, -3514346, 9559472, 32436149, 1193085, 6872280, 32322938],
                    [113799847, 0, 121625783, 1976393, -16648932, -13031388, 12813392, 15235089, -6305941, 16850195, -25263978, 54674554, 814975, -32322938, 84826536],
                    [-14224874, -16928428, 1976393, 72097878, 41010072, 113800106, -20390594, 23243989, 8390475, -38566718, 21322785, 19243626, 10100269, 3514346, 16850195],
                    [1086809, -22536314, -16648932, 41010072, 115620471, 0, -37316163, -44421611, -62948059, -21322785, 27529730, -10258447, -1927258, 9559472, 25263978],
                    [-2936314, -51451282, -13031388, 113800106, 0, 178796399, 32551535, 29731527, -76292993, 19243626, 10258447, -10735572, 6043089, -32436149, 54674554],
                    [-12222966, -12772880, 12813392, -20390594, -37316163, 32551535, 87601578, 0, 227370081, -20390594, 37316163, 32551535, -12222966, 12772880, 12813392],
                    [4284457, 12392085, 15235089, 23243989, -44421611, 29731527, 0, 116397649, 0, -23243989, -44421611, -29731527, -4284457, 12392085, -15235089],
                    [3955028, -534591, -6305941, 8390475, -62948059, -76292993, 227370081, 0, 174836731, 8390475, 62948059, -76292993, 3955028, 534591, -6305941],
                    [10100269, -3514346, 16850195, -38566718, -21322785, 19243626, -20390594, -23243989, 8390475, 72097878, -41010072, 113800106, -14224874, 16928428, 1976393],
                    [1927258, 9559472, -25263978, 21322785, 27529730, 10258447, 37316163, -44421611, 62948059, -41010072, 115620471, 0, -1086809, -22536314, 16648932],
                    [6043089, 32436149, 54674554, 19243626, -10258447, -10735572, 32551535, -29731527, -76292993, 113800106, 0, 178796399, -2936314, 51451282, -13031388],
                    [-4047220, 1193085, 814975, 10100269, -1927258, 6043089, -12222966, -4284457, 3955028, -14224874, -1086809, -2936314, 19228297, -19571873, 113799847],
                    [-1193085, 6872280, -32322938, 3514346, 9559472, -32436149, 12772880, 12392085, 534591, 16928428, -22536314, 51451282, -19571873, 68905052, 0],
                    [814975, 32322938, 84826536, 16850195, 25263978, 54674554, 12813392, -15235089, -6305941, 1976393, 16648932, -13031388, 113799847, 0, 121625783],
                ],
            },
            {
                "step": 120,
                "Q": [
                    [2708632, 3693781, 113800738, -5196538, -579041, -2636597, 2831601, 120594, -216264, -1911398, -35471, 1476769, 716565, 56171, -151498],
                    [3693781, 20738921, 0, -8036329, -7560510, -18133484, -599496, 140338, 4641681, -179118, 7000774, 16829587, -56171, -290856, -1759725],
                    [113800738, 0, 39236581, 5152287, 3993836, -12124916, 2654359, 2508226, -2933470, 2953735, -16290350, 34616711, -151498, 1759725, 302768],
                    [-5196538, -8036329, 5152287, 18563532, 8489527, 113800590, -11095853, 3347519, 2038255, 2424449, 4175961, 939533, -1911398, 179118, 2953735],
                    [-579041, -7560510, 3993836, 8489527, 23096331, 0, -4507795, -3471208, -13770192, -4175961, 2051310, 2873499, 35471, 7000774, 16290350],
                    [-2636597, -18133484, -12124916, 113800590, 0, 53540389, 4900073, 4790163, -14415129, 939533, -2873499, -14686892, 1476769, -16829587, 34616711],
                    [2831601, -599496, 2654359, -11095853, -4507795, 4900073, 20723759, 0, 227369744, -11095853, 4507795, 4900073, 2831601, 599496, 2654359],
                    [120594, 140338, 2508226, 3347519, -3471208, 4790163, 0, 11587146, 0, -3347519, -3471208, -4790163, -120594, 140338, -2508226],
                    [-216264, 4641681, -2933470, 2038255, -13770192, -14415129, 227369744, 0, 30438636, 2038255, 13770192, -14415129, -216264, -4641681, -2933470],
                    [-1911398, -179118, 2953735, 2424449, -4175961, 939533, -11095853, -3347519, 2038255, 18563532, -8489527, 113800590, -5196538, 8036329, 5152287],
                    [-35471, 7000774, -16290350, 4175961, 2051310, -2873499, 4507795, -3471208, 13770192, -8489527, 23096331, 0, 579041, -7560510, -3993836],
                    [1476769, 16829587, 34616711, 939533, 2873499, -14686892, 4900073, -4790163, -14415129, 113800590, 0, 53540389, -2636597, 18133484, -12124916],
                    [716565, -56171, -151498, -1911398, 35471, 1476769, 2831601, -120594, -216264, -5196538, 579041, -2636597, 2708632, -3693781, 113800738],
                    [56171, -290856, 1759725, 179118, 7000774, -16829587, 599496, 140338, -4641681, 8036329, -7560510, 18133484, -3693781, 20738921, 0],
                    [-151498, -1759725, 302768, 2953735, 16290350, 34616711, 2654359, -2508226, -2933470, 5152287, -3993836, -12124916, 113800738, 0, 39236581],
                ],
            },
            {
                "step": 140,
                "Q": [
                    [1647030, 1042062, 113800924, -2157450, 879296, 8080, 1280212, 538697, -393548, -1746451, -554806, -406443, 852948, -389818, -57425],
                    [1042062, 2987138, 0, -2294900, -753190, -2028463, 1072296, 326272, 1459651, -1034355, 752553, 972884, 389818, -644746, -72492],
                    [113800924, 0, 7562896, 725501, -47585, -1886754, 71187, 230645, 1739946, 292233, -2745959, 4971689, -57425, 72492, -2314660],
                    [-2157450, -2294900, 725501, 6135918, 1495825, 113800871, -4853866, 1149719, 810002, 3207060, 809594, 895425, -1746451, 1034355, 292233],
                    [879296, -753190, -47585, 1495825, 6057174, 0, -2681502, -16051, -3753892, -809594, -41472, 1814041, 554806, 752553, 2745959],
                    [8080, -2028463, -1886754, 113800871, 0, 10536888, 1429363, 1645196, -6205510, 895425, -1814041, 3289510, -406443, -972884, 4971689],
                    [1280212, 1072296, 71187, -4853866, -2681502, 1429363, 8132327, 0, 227370423, -4853866, 2681502, 1429363, 1280212, -1072296, 71187],
                    [538697, 326272, 230645, 1149719, -16051, 1645196, 0, 4083848, 0, -1149719, -16051, -1645196, -538697, 326272, -230645],
                    [-393548, 1459651, 1739946, 810002, -3753892, -6205510, 227370423, 0, 10626614, 810002, 3753892, -6205510, -393548, -1459651, 1739946],
                    [-1746451, -1034355, 292233, 3207060, -809594, 895425, -4853866, -1149719, 810002, 6135918, -1495825, 113800871, -2157450, 2294900, 725501],
                    [-554806, 752553, -2745959, 809594, -41472, -1814041, 2681502, -16051, 3753892, -1495825, 6057174, 0, -879296, -753190, 47585],
                    [-406443, 972884, 4971689, 895425, 1814041, 3289510, 1429363, -1645196, -6205510, 113800871, 0, 10536888, 8080, 2028463, -1886754],
                    [852948, 389818, -57425, -1746451, 554806, -406443, 1280212, -538697, -393548, -2157450, -879296, 8080, 1647030, -1042062, 113800924],
                    [-389818, -644746, 72492, 1034355, 752553, -972884, -1072296, 326272, -1459651, 2294900, -753190, 2028463, -1042062, 2987138, 0],
                    [-57425, -72492, -2314660, 292233, 2745959, 4971689, 71187, -230645, 1739946, 725501, 47585, -1886754, 113800924, 0, 7562896],
                ],
            },
        ],
    },
    "3": {
        "weight": 1000,
        "h": 0,
        "grids": [
            {
                "step": 20,
                "Q": [
                    [4977339060, 706475230, 229255610, -2951611587, 653500567, 128662675, -930786005, 774039448, 289833916, 787099836, -196723630, -327634562, -917750376, 125834854, -94144561, -600302357, 135197833, -114292269, -603210392, 29466620, -22817498, 183792983, 69334275, 21871626],
                    [706475230, 558036651, 520256, -214498151, -40656977, -27268865, -437800992, 73968073, 48927168, 89213299, -307073371, -228710118, -75372217, -61647117, -76836671, 7353153, 27971467, -66800091, -54834547, 44735833, -61476001, -69334275, 116300998, 69319616],
                    [229255610, 520256, 332834854, 5255804, 6320967, -20010277, 262574420, -54622813, -17124228, 44308624, 228026819, -218794719, 65091078, 69369819, -151161810, -73386324, 26600434, -51210299, 20381510, 18594745, -38382284, 21871626, -69319616, 189995461],
                    [-2951611587, -214498151, 5255804, 5522705680, -126571527, 224793911, -3136014600, -95239227, -70782161, 967601983, 509847804, 296961553, 435884563, -57213865, -109632501, -386031442, 71444672, 10793657, 149361882, 127740000, -60201183, -603210392, 54834547, 20381510],
                    [653500567, -40656977, 6320967, -126571527, 451340077, 357922, -227176098, 4746567, -23859584, -27739049, 51228697, 16421781, -34343234, -81170154, -106640805, -104078053, 20422789, -33889368, -127740000, 1802171, -9990461, -29466620, 44735833, -18594745],
                    [128662675, -27268865, -20010277, 224793911, 357922, 148882951, -52129193, 52564137, -1754498, 151859819, -62270023, 22218623, -67373304, 63534420, -51715262, 75295220, 28196260, -41547970, -60201183, 9990461, -20097827, -22817498, 61476001, -38382284],
                    [-930786005, -437800992, 262574420, -3136014600, -227176098, -52129193, 8122504228, -151170399, 226264490, -4143391391, 233322158, 25065624, 91390895, 594997087, 341785277, 1018211509, -48321403, -53508248, -386031442, 104078053, 75295220, -600302357, -7353153, -73386324],
                    [774039448, 73968073, -54622813, -95239227, 4746567, 52564137, -151170399, 580612385, 212836, 41310592, -68498612, -82706543, -440859025, 81482742, 36347317, 48321403, -109549152, -140993879, -71444672, 20422789, -28196260, -135197833, 27971467, -26600434],
                    [289833916, 48927168, -17124228, -70782161, -23859584, -1754498, 226264490, 212836, 193884062, 52190418, 33678701, -14921812, 217336640, -57298155, 21013819, -53508248, 140993879, -92498633, 10793657, 33889368, -41547970, -114292269, 66800091, -51210299],
                    [787099836, 89213299, 44308624, 967601983, -27739049, 151859819, -4143391391, 41310592, 52190418, 6396596690, 323568497, 227058643, -3582385782, 195780535, -44436435, 91390895, 440859025, 217336640, 435884563, 34343234, -67373304, -917750376, 75372217, 65091078],
                    [-196723630, -307073371, 228026819, 509847804, 51228697, -62270023, 233322158, -68498612, 33678701, 323568497, 857561488, 68307, -195780535, -43926863, -59806099, -594997087, 81482742, 57298155, 57213865, -81170154, -63534420, -125834854, -61647117, -69369819],
                    [-327634562, -228710118, -218794719, 296961553, 16421781, 22218623, 25065624, -82706543, -14921812, 227058643, 68307, 344387571, -44436435, 59806099, 30711997, 341785277, -36347317, 21013819, -109632501, 106640805, -51715262, -94144561, 76836671, -151161810],
                    [-917750376, -75372217, 65091078, 435884563, -34343234, -67373304, 91390895, -440859025, 217336640, -3582385782, -195780535, -44436435, 6396596690, -323568497, 227058643, -4143391391, -41310592, 52190418, 967601983, 27739049, 151859819, 787099836, -89213299, 44308624],
                    [125834854, -61647117, 69369819, -57213865, -81170154, 63534420, 594997087, 81482742, -57298155, 195780535, -43926863, 59806099, -323568497, 857561488, -68307, -233322158, -68498612, -33678701, -509847804, 51228697, 62270023, 196723630, -307073371, -228026819],
                    [-94144561, -76836671, -151161810, -109632501, -106640805, -51715262, 341785277, 36347317, 21013819, -44436435, -59806099, 30711997, 227058643, -68307, 344387571, 25065624, 82706543, -14921812, 296961553, -16421781, 22218623, -327634562, 228710118, -218794719],
                    [-600302357, 7353153, -73386324, -386031442, -104078053, 75295220, 1018211509, 48321403, -53508248, 91390895, -594997087, 341785277, -4143391391, -233322158, 25065624, 8122504228, 151170399, 226264490, -3136014600, 227176098, -52129193, -930786005, 437800992, 262574420],
                    [135197833, 27971467, 26600434, 71444672, 20422789, 28196260, -48321403, -109549152, 140993879, 440859025, 81482742, -36347317, -41310592, -68498612, 82706543, 151170399, 580612385, -212836, 95239227, 4746567, -52564137, -774039448, 73968073, 54622813],
                    [-114292269, -66800091, -51210299, 10793657, -33889368, -41547970, -53508248, -140993879, -92498633, 217336640, 57298155, 21013819, 52190418, -33678701, -14921812, 226264490, -212836, 193884062, -70782161, 23859584, -1754498, 289833916, -48927168, -17124228],
                    [-603210392, -54834547, 20381510, 149361882, -127740000, -60201183, -386031442, -71444672, 10793657, 435884563, 57213865, -109632501, 967601983, -509847804, 296961553, -3136014600, 95239227, -70782161, 5522705680, 126571527, 224793911, -2951611587, 214498151, 5255804],
                    [29466620, 44735833, 18594745, 127740000, 1802171, 9990461, 104078053, 20422789, 33889368, 34343234, -81170154, 106640805, 27739049, 51228697, -16421781, 227176098, 4746567, 23859584, 126571527, 451340077, -357922, -653500567, -40656977, -6320967],
                    [-22817498, -61476001, -38382284, -60201183, -9990461, -20097827, 75295220, -28196260, -41547970, -67373304, -63534420, -51715262, 151859819, 62270023, 22218623, -52129193, -52564137, -1754498, 224793911, -357922, 148882951, 128662675, 27268865, -20010277],
                    [183792983, -69334275, 21871626, -603210392, -29466620, -22817498, -600302357, -135197833, -114292269, -917750376, -125834854, -94144561, 787099836, 196723630, -327634562, -930786005, -774039448, 289833916, -2951611587, -653500567, 128662675, 4977339060, -706475230, 226708366],
                    [69334275, 116300998, -69319616, 54834547, 44735833, 61476001, -7353153, 27971467, 66800091, 75372217, -61647117, 76836671, -89213299, -307073371, 228710118, 437800992, 73968073, -48927168, 214498151, -40656977, 27268865, -706475230, 558036651, -520256],
                    [21871626, 69319616, 189995461, 20381510, -18594745, -38382284, -73386324, -26600434, -51210299, 65091078, -69369819, -151161810, 44308624, -228026819, -218794719, 262574420, 54622813, -17124228, 5255804, -6320967, -20010277, 226708366, -520256, 332834854],
                ],
            },
            {
                "step": 46,
                "Q": [
                    [528762893, 352968130, 225591564, -16746913, 106507400, -78723673, -50722551, 125293783, -101390138, 69578109, 268203628, -62107864, 12950956, 300879951, 608738, -132530755, 210559160, 25694798, -166032267, 165774744, 13443162, -272672378, 78538063, 95528439],
                    [352968130, 682040948, -551548, -152755961, -315059431, -269189887, -133605923, -104752074, -175987327, 49880365, 105975202, -126251337, -17442224, 164075776, -15838574, -32265154, 87273319, 35865564, -53514657, 56041722, 38515337, -78538063, -3098795, 150617072],
                    [225591564, -551548, 633451557, -60256710, -132909595, -88698734, 94546647, 53496489, -311023453, 86344552, 71636729, -302985603, -13507928, -3179375, -178254399, -11251438, -23586689, 71073237, 101786704, -206549380, 222015733, 95528439, -150617072, 216705405],
                    [-16746913, -152755961, -60256710, 596855391, 636554527, 225870634, -5210583, 103874771, -81013000, -234488670, 31543295, -122814723, 14500708, 124851313, -63340013, -9950929, 202897931, -13118707, -211597439, 188664601, 18415987, -166032267, 53514657, 101786704],
                    [106507400, -315059431, -132909595, 636554527, 1453685409, -697985, -53059660, -250393616, -331226438, -294512670, -60793662, -224026656, 845893, 128049619, -163401016, -119308905, 257767694, -24027706, -188664601, 252659614, 38796970, -165774744, 56041722, 206549380],
                    [-78723673, -269189887, -88698734, 225870634, -697985, 600343172, -20190536, 93907663, -91254692, 187872929, 49603990, -261888060, 57192789, 79989736, -251262654, 19417938, 4720849, -137068458, 18415987, -38796970, 156558060, 13443162, -38515337, 222015733],
                    [-50722551, -133605923, 94546647, -5210583, -53059660, -20190536, 786633489, 433302440, 225537048, -184335557, 150527517, 6070530, -372267037, 88029131, 24105734, -5290131, 71772283, -2420363, -9950929, 119308905, 19417938, -132530755, 32265154, -11251438],
                    [125293783, -104752074, 53496489, 103874771, -250393616, 93907663, 433302440, 1232671188, -559948, -63365609, -181745464, -210290178, -113427922, 69000525, 3179909, -71772283, 137921930, -104773521, -202897931, 257767694, -4720849, -210559160, 87273319, 23586689],
                    [-101390138, -175987327, -311023453, -81013000, -331226438, -91254692, 225537048, -559948, 558799455, -54501384, 118466554, 59074278, 96258903, -38950362, -46797357, -2420363, 104773521, -187725567, -13118707, 24027706, -137068458, 25694798, -35865564, 71073237],
                    [69578109, 49880365, 86344552, -234488670, -294512670, 187872929, -184335557, -63365609, -54501384, 1324819897, 298896429, 226752407, -556789886, 217966941, 73831685, -372267037, 113427922, 96258903, 14500708, -845893, 57192789, 12950956, 17442224, -13507928],
                    [268203628, 105975202, 71636729, 31543295, -60793662, 49603990, 150527517, -181745464, 118466554, 298896429, 1216285615, -228544, -217966941, -90660444, -140584453, -88029131, 69000525, 38950362, -124851313, 128049619, -79989736, -300879951, 164075776, 3179375],
                    [-62107864, -126251337, -302985603, -122814723, -224026656, -261888060, 6070530, -210290178, 59074278, 226752407, -228544, 626446610, 73831685, 140584453, 127357788, 24105734, -3179909, -46797357, -63340013, 163401016, -251262654, 608738, 15838574, -178254399],
                    [12950956, -17442224, -13507928, 14500708, 845893, 57192789, -372267037, -113427922, 96258903, -556789886, -217966941, 73831685, 1324819897, -298896429, 226752407, -184335557, 63365609, -54501384, -234488670, 294512670, 187872929, 69578109, -49880365, 86344552],
                    [300879951, 164075776, -3179375, 124851313, 128049619, 79989736, 88029131, 69000525, -38950362, 217966941, -90660444, 140584453, -298896429, 1216285615, 228544, -150527517, -181745464, -118466554, -31543295, -60793662, -49603990, -268203628, 105975202, -71636729],
                    [608738, -15838574, -178254399, -63340013, -163401016, -251262654, 24105734, 3179909, -46797357, 73831685, -140584453, 127357788, 226752407, 228544, 626446610, 6070530, 210290178, 59074278, -122814723, 224026656, -261888060, -62107864, 126251337, -302985603],
                    [-132530755, -32265154, -11251438, -9950929, -119308905, 19417938, -5290131, -71772283, -2420363, -372267037, -88029131, 24105734, -184335557, -150527517, 6070530, 786633489, -433302440, 225537048, -5210583, 53059660, -20190536, -50722551, 133605923, 94546647],
                    [210559160, 87273319, -23586689, 202897931, 257767694, 4720849, 71772283, 137921930, 104773521, 113427922, 69000525, -3179909, 63365609, -181745464, 210290178, -433302440, 1232671188, 559948, -103874771, -250393616, -93907663, -125293783, -104752074, -53496489],
                    [25694798, 35865564, 71073237, -13118707, -24027706, -137068458, -2420363, -104773521, -187725567, 96258903, 38950362, -46797357, -54501384, -118466554, 59074278, 225537048, 559948, 558799455, -81013000, 331226438, -91254692, -101390138, 175987327, -311023453],
                    [-166032267, -53514657, 101786704, -211597439, -188664601, 18415987, -9950929, -202897931, -13118707, 14500708, -124851313, -63340013, -234488670, -31543295, -122814723, -5210583, -103874771, -81013000, 596855391, -636554527, 225870634, -16746913, 152755961, -60256710],
                    [165774744, 56041722, -206549380, 188664601, 252659614, -38796970, 119308905, 257767694, 24027706, -845893, 128049619, 163401016, 294512670, -60793662, 224026656, 53059660, -250393616, 331226438, -636554527, 1453685409, 697985, -106507400, -315059431, 132909595],
                    [13443162, 38515337, 222015733, 18415987, 38796970, 156558060, 19417938, -4720849, -137068458, 57192789, -79989736, -251262654, 187872929, -49603990, -261888060, -20190536, -93907663, -91254692, 225870634, 697985, 600343172, -78723673, 269189887, -88698734],
                    [-272672378, -78538063, 95528439, -166032267, -165774744, 13443162, -132530755, -210559160, 25694798, 12950956, -300879951, 608738, 69578109, -268203628, -62107864, -50722551, -125293783, -101390138, -16746913, -106507400, -78723673, 528762893, -352968130, 225591564],
                    [78538063, -3098795, -150617072, 53514657, 56041722, -38515337, 32265154, 87273319, -35865564, 17442224, 164075776, 15838574, -49880365, 105975202, 126251337, 133605923, -104752074, 175987327, 152755961, -315059431, 269189887, -352968130, 682040948, 551548],
                    [95528439, 150617072, 216705405, 101786704, 206549380, 222015733, -11251438, 23586689, 71073237, -13507928, 3179375, -178254399, 86344552, -71636729, -302985603, 94546647, -53496489, -311023453, -60256710, 132909595, -88698734, 225591564, 551548, 633451557],
                ],
            },
        ],
        "lower": 94488608,
        "scalar": 999999,
        "mesh": 1024,
    },
    "4": {
        "weight": 1000,
        "h": 0,
        "mesh": 1024,
        "grids": [
            {
                "points": [0, 36, 57, 73, 85, 101, 122, 158],
                "Q": [
                    [97167125, 8973218, 737096143, -90408962, 41606875, 10363241, 18056749, -12537994, -5332881, 19173254, -1562754, -1604780, -14791441, 9255959, 1254244, -2869360, 10813037, 627204, -25372584, -910811, 108244, -901765, 225671, -500590],
                    [8973218, 11636015, -723256, -59442397, -8058418, -377361, 8019671, -13857792, -2847998, 41388518, -9021377, -1987670, -11394192, 2094257, 17033, 5101547, -1072555, -1155183, 7045261, 263231, -966308, -225671, 1914448, 1224475],
                    [737096143, -723256, 6131566, 26424143, 4888983, -2574416, 2606545, 8457462, -1620541, -28674528, -3116202, -362147, 5715402, 8913809, -2649933, -505279, 2457478, -1240252, -7198738, 1170815, 489385, -500590, -1224475, 2507390],
                    [-90408962, -59442397, 26424143, 1212203103, 106928358, 108237144, -49066988, 256747019, 35089886, -720126446, 174717068, 19116977, -59933788, -43562497, -36533533, -97241520, 41533365, 4933415, -168776282, 37363584, 9538550, -25372584, -7045261, -7198738],
                    [41606875, -8058418, 4888983, 106928358, 62561512, -428913, -17273098, 4242042, -3678805, -61845569, 15291585, -122679, -15161706, 4910089, -4239345, -17949334, 9656560, -355233, -37363584, 2050477, 512133, 910811, 263231, -1170815],
                    [10363241, -377361, -2574416, 108237144, -428913, 10257901, 14920414, -1944820, -2876338, 9352001, -4761373, -2457664, -7749525, 1747798, -616592, 10852528, -1254355, -1312169, 9538550, -512133, -785269, 108244, 966308, 489385],
                    [18056749, 8019671, 2606545, -49066988, -17273098, 14920414, 1421606443, 23472366, 108218920, -732794069, 310989243, 52001464, -365930542, 10141998, -15443153, -190390894, 20136174, -4388060, -97241520, 17949334, 10852528, -2869360, -5101547, -505279],
                    [-12537994, -13857792, 8457462, 256747019, 4242042, -1944820, 23472366, 117125615, -182314, -185333565, 7941676, -5386136, -9720361, -15391629, -11175889, -20136174, 15475476, 2100590, -41533365, 9656560, 1254355, -10813037, -1072555, -2457478],
                    [-5332881, -2847998, -1620541, 35089886, -3678805, -2876338, 108218920, -182314, 16418756, 6443715, -3570103, 3471143, -17539889, 20874924, -13281458, -4388060, -2100590, 355102, 4933415, 355233, -1312169, 627204, 1155183, -1240252],
                    [19173254, 41388518, -28674528, -720126446, -61845569, 9352001, -732794069, -185333565, 6443715, 2453394158, -247061140, 108197964, -581431120, 267956907, 53349993, -365930542, 9720361, -17539889, -59933788, 15161706, -7749525, -14791441, 11394192, 5715402],
                    [-1562754, -9021377, -3116202, 174717068, 15291585, -4761373, 310989243, 7941676, -3570103, -247061140, 463565455, -23767, -267956907, -336570055, -139246941, -10141998, -15391629, -20874924, 43562497, 4910089, -1747798, -9255959, 2094257, -8913809],
                    [-1604780, -1987670, -362147, 19116977, -122679, -2457664, 52001464, -5386136, 3471143, 108197964, -23767, 81152790, 53349993, 139246941, -65903707, -15443153, 11175889, -13281458, -36533533, 4239345, -616592, 1254244, -17033, -2649933],
                    [-14791441, -11394192, 5715402, -59933788, -15161706, -7749525, -365930542, -9720361, -17539889, -581431120, -267956907, 53349993, 2453394158, 247061140, 108197964, -732794069, 185333565, 6443715, -720126446, 61845569, 9352001, 19173254, -41388518, -28674528],
                    [9255959, 2094257, 8913809, -43562497, 4910089, 1747798, 10141998, -15391629, 20874924, 267956907, -336570055, 139246941, 247061140, 463565455, 23767, -310989243, 7941676, 3570103, -174717068, 15291585, 4761373, 1562754, -9021377, 3116202],
                    [1254244, 17033, -2649933, -36533533, -4239345, -616592, -15443153, -11175889, -13281458, 53349993, -139246941, -65903707, 108197964, 23767, 81152790, 52001464, 5386136, 3471143, 19116977, 122679, -2457664, -1604780, 1987670, -362147],
                    [-2869360, 5101547, -505279, -97241520, -17949334, 10852528, -190390894, -20136174, -4388060, -365930542, -10141998, -15443153, -732794069, -310989243, 52001464, 1421606443, -23472366, 108218920, -49066988, 17273098, 14920414, 18056749, -8019671, 2606545],
                    [10813037, -1072555, 2457478, 41533365, 9656560, -1254355, 20136174, 15475476, -2100590, 9720361, -15391629, 11175889, 185333565, 7941676, 5386136, -23472366, 117125615, 182314, -256747019, 4242042, 1944820, 12537994, -13857792, -8457462],
                    [627204, -1155183, -1240252, 4933415, -355233, -1312169, -4388060, 2100590, 355102, -17539889, -20874924, -13281458, 6443715, 3570103, 3471143, 108218920, 182314, 16418756, 35089886, 3678805, -2876338, -5332881, 2847998, -1620541],
                    [-25372584, 7045261, -7198738, -168776282, -37363584, 9538550, -97241520, -41533365, 4933415, -59933788, 43562497, -36533533, -720126446, -174717068, 19116977, -49066988, -256747019, 35089886, 1212203103, -106928358, 108237144, -90408962, 59442397, 26424143],
                    [-910811, 263231, 1170815, 37363584, 2050477, -512133, 17949334, 9656560, 355233, 15161706, 4910089, 4239345, 61845569, 15291585, 122679, 17273098, 4242042, 3678805, -106928358, 62561512, 428913, -41606875, -8058418, -4888983],
                    [108244, -966308, 489385, 9538550, 512133, -785269, 10852528, 1254355, -1312169, -7749525, -1747798, -616592, 9352001, 4761373, -2457664, 14920414, 1944820, -2876338, 108237144, 428913, 10257901, 10363241, 377361, -2574416],
                    [-901765, -225671, -500590, -25372584, 910811, 108244, -2869360, -10813037, 627204, -14791441, -9255959, 1254244, 19173254, 1562754, -1604780, 18056749, 12537994, -5332881, -90408962, -41606875, 10363241, 97167125, -8973218, 108324455],
                    [225671, 1914448, -1224475, -7045261, 263231, 966308, -5101547, -1072555, 1155183, 11394192, 2094257, -17033, -41388518, -9021377, 1987670, -8019671, -13857792, 2847998, 59442397, -8058418, 377361, -8973218, 11636015, 723256],
                    [-500590, 1224475, 2507390, -7198738, -1170815, 489385, -505279, -2457478, -1240252, 5715402, -8913809, -2649933, -28674528, 3116202, -362147, 2606545, -8457462, -1620541, 26424143, -4888983, -2574416, 108324455, 723256, 6131566],
                ],
            },
            {
                "points": [0, 64, 110, 146, 172, 208, 254, 318],
                "Q": [
                    [989591263, 623036149, 174053271, -26932744, 171478990, -211010705, -226011062, 429696477, -82729405, 425364965, 310165876, -45343624, -388913686, 362037870, 17310923, -428642629, 204505859, 16682546, -477278721, 24359980, 40540836, 106026881, -13370925, 87566570],
                    [623036149, 1112259946, -520813, -358257831, -636675314, -451906588, -193247149, -100314188, -204820772, 339669502, 149609162, -136400424, -96505543, 259767148, -37935756, -218819467, 330515970, 23507172, -189434904, 56448480, 124176982, 13370925, -109210092, 141421500],
                    [174053271, -520813, 706252102, -66890966, -103026052, -264486281, 54549872, 86263548, -485113612, 157996623, 69039593, -204043971, -65373702, 76433660, -209321969, 3439723, -35201427, 118983689, 155884065, -256638786, 456238463, 87566570, -141421500, 50027591],
                    [-26932744, -358257831, -66890966, 2512428093, 1802747553, 173617330, -408902145, 177402406, -308538536, -256912596, 429460366, -154689934, -466049474, 407768387, -82772572, -185756004, 607807413, -57056234, -719398785, 504966346, 9028954, -477278721, 189434904, 155884065],
                    [171478990, -636675314, -103026052, 1802747553, 2932994935, -219886, -596853505, -699201554, -573566424, -445540201, 53681735, -191125439, -141895724, -8279501, -221158408, -322594759, 321250330, -171050642, -504966346, 413607177, -12476882, -24359980, 56448480, 256638786],
                    [-211010705, -451906588, -264486281, 173617330, -219886, 1084552188, 31490809, 72394553, -157582517, 436813151, 31709763, -326881526, 131228924, 130097660, -242638686, -27317676, 186163148, -412728208, 9028954, 12476882, -18996796, 40540836, -124176982, 456238463],
                    [-226011062, -193247149, 54549872, -408902145, -596853505, 31490809, 4910602442, 1538998710, 172377565, -3422815898, 1604910162, 645085252, -877164143, -1357664719, -585229568, 633634033, 317587456, -38956146, -185756004, 322594759, -27317676, -428642629, 218819467, 3439723],
                    [429696477, -100314188, 86263548, 177402406, -699201554, 72394553, 1538998710, 3472519794, -214725, -771153308, -309496024, -138645421, -274928951, -238759581, -213319638, -317587456, -204377835, -251809828, -607807413, 321250330, -186163148, -204505859, 330515970, 35201427],
                    [-82729405, -204820772, -485113612, -308538536, -573566424, -157582517, 172377565, -214725, 1121480373, -47310660, 189405472, -762381, 158084912, 92753037, 34664936, -38956146, 251809828, -335444215, -57056234, 171050642, -412728208, 16682546, -23507172, 118983689],
                    [425364965, 339669502, 157996623, -256912596, -445540201, 436813151, -3422815898, -771153308, -47310660, 7944444304, -501039369, 177312768, -2861596105, 2448251727, 836620211, -877164143, 274928951, 158084912, -466049474, 141895724, 131228924, -388913686, 96505543, -65373702],
                    [310165876, 149609162, 69039593, 429460366, 53681735, 31709763, 1604910162, -309496024, 189405472, -501039369, 2910529366, -116136, -2448251727, -619806535, -137109233, 1357664719, -238759581, -92753037, -407768387, -8279501, -130097660, -362037870, 259767148, -76433660],
                    [-45343624, -136400424, -204043971, -154689934, -191125439, -326881526, 645085252, -138645421, -762381, 177312768, -116136, 833825615, 836620211, 137109233, -11296407, -585229568, 213319638, 34664936, -82772572, 221158408, -242638686, 17310923, 37935756, -209321969],
                    [-388913686, -96505543, -65373702, -466049474, -141895724, 131228924, -877164143, -274928951, 158084912, -2861596105, -2448251727, 836620211, 7944444304, 501039369, 177312768, -3422815898, 771153308, -47310660, -256912596, 445540201, 436813151, 425364965, -339669502, 157996623],
                    [362037870, 259767148, 76433660, 407768387, -8279501, 130097660, -1357664719, -238759581, 92753037, 2448251727, -619806535, 137109233, 501039369, 2910529366, 116136, -1604910162, -309496024, -189405472, -429460366, 53681735, -31709763, -310165876, 149609162, -69039593],
                    [17310923, -37935756, -209321969, -82772572, -221158408, -242638686, -585229568, -213319638, 34664936, 836620211, -137109233, -11296407, 177312768, 116136, 833825615, 645085252, 138645421, -762381, -154689934, 191125439, -326881526, -45343624, 136400424, -204043971],
                    [-428642629, -218819467, 3439723, -185756004, -322594759, -27317676, 633634033, -317587456, -38956146, -877164143, 1357664719, -585229568, -3422815898, -1604910162, 645085252, 4910602442, -1538998710, 172377565, -408902145, 596853505, 31490809, -226011062, 193247149, 54549872],
                    [204505859, 330515970, -35201427, 607807413, 321250330, 186163148, 317587456, -204377835, 251809828, 274928951, -238759581, 213319638, 771153308, -309496024, 138645421, -1538998710, 3472519794, 214725, -177402406, -699201554, -72394553, -429696477, -100314188, -86263548],
                    [16682546, 23507172, 118983689, -57056234, -171050642, -412728208, -38956146, -251809828, -335444215, 158084912, -92753037, 34664936, -47310660, -189405472, -762381, 172377565, 214725, 1121480373, -308538536, 573566424, -157582517, -82729405, 204820772, -485113612],
                    [-477278721, -189434904, 155884065, -719398785, -504966346, 9028954, -185756004, -607807413, -57056234, -466049474, -407768387, -82772572, -256912596, -429460366, -154689934, -408902145, -177402406, -308538536, 2512428093, -1802747553, 173617330, -26932744, 358257831, -66890966],
                    [24359980, 56448480, -256638786, 504966346, 413607177, 12476882, 322594759, 321250330, 171050642, 141895724, -8279501, 221158408, 445540201, 53681735, 191125439, 596853505, -699201554, 573566424, -1802747553, 2932994935, 219886, -171478990, -636675314, 103026052],
                    [40540836, 124176982, 456238463, 9028954, -12476882, -18996796, -27317676, -186163148, -412728208, 131228924, -130097660, -242638686, 436813151, -31709763, -326881526, 31490809, -72394553, -157582517, 173617330, 219886, 1084552188, -211010705, 451906588, -264486281],
                    [106026881, 13370925, 87566570, -477278721, -24359980, 40540836, -428642629, -204505859, 16682546, -388913686, -362037870, 17310923, 425364965, -310165876, -45343624, -226011062, -429696477, -82729405, -26932744, -171478990, -211010705, 989591263, -623036149, 174053271],
                    [-13370925, -109210092, -141421500, 189434904, 56448480, -124176982, 218819467, 330515970, -23507172, 96505543, 259767148, 37935756, -339669502, 149609162, 136400424, 193247149, -100314188, 204820772, 358257831, -636675314, 451906588, -623036149, 1112259946, 520813],
                    [87566570, 141421500, 50027591, 155884065, 256638786, 456238463, 3439723, 35201427, 118983689, -65373702, -76433660, -209321969, 157996623, -69039593, -204043971, 54549872, -86263548, -485113612, -66890966, 103026052, -264486281, 174053271, 520813, 706252102],
                ],
            },
        ],
        "scalar": 1000000,
        "lower": 94365523,
    },
    "5": {
        "weight": 1000,
        "h": 0,
        "grids": [
            {
                "step": 20,
                "Q": [
                    [1793278189, 223595374, 220141984, -301022509, 301009289, 9745847, 519984668, 353598917, -10102497, 137150220, 382769528, -14177951, -429229739, 399960415, 290355, -589882445, 286821341, -5178620, -580905131, 172118240, -3291285, -551292195, 56518744, 5339208],
                    [223595374, 149370867, 94001, -132034151, -103105222, -41473742, 34730934, 52971770, 4266734, 48809965, -13507072, -16699151, -48379326, 38561593, -3088978, -42416706, 25289211, -5604683, -30397844, 17326084, -4404031, -56518744, 18388647, 7646605],
                    [220141984, 94001, 33536939, 60240601, 44914518, -26314692, -797746, -7554772, 2730135, -17993914, 14415717, -15243913, 4824325, 5765006, -385913, -912501, 812113, -1040558, -5643989, 4438634, -2657425, 5339208, -7646605, 10620471],
                    [-301022509, -132034151, 60240601, 2265946781, 193737414, 200510968, -286881138, 424818796, 46923563, -6889762, 375865711, 8734992, -57740616, 319400446, -1130967, -531087801, 270832371, 9923692, -498423100, 166369182, 2372180, -580905131, 30397844, -5643989],
                    [301009289, -103105222, 44914518, 193737414, 342214455, 88043, 101744764, -54671572, -49023758, -6926713, 186409246, 18026121, -71876303, 70507462, -9102439, -179251491, 95175586, 780226, -166369182, 46462597, 399035, -172118240, 17326084, -4438634],
                    [9745847, -41473742, -26314692, 200510968, 88043, 54964412, 10419027, 56208923, -29107650, 4210878, -16121287, 12729100, -12637279, 8644719, -12515566, 2612103, 1256151, 1568250, 2372180, -399035, 1044922, -3291285, 4404031, -2657425],
                    [519984668, 34730934, -797746, -286881138, 101744764, 10419027, 2061119029, 171150937, 200752193, -658767312, 482314128, 51367577, -180352874, 314849063, -3961807, -333554120, 242147543, -5439086, -531087801, 179251491, 2612103, -589882445, 42416706, -912501],
                    [353598917, 52971770, -7554772, 424818796, -54671572, 56208923, 171150937, 477534335, 52006, -18148858, 213953, -57182885, -132249274, 234640992, 12387087, -242147543, 99760184, -8169144, -270832371, 95175586, -1256151, -286821341, 25289211, -812113],
                    [-10102497, 4266734, 2730135, 46923563, -49023758, -29107650, 200752193, 52006, 60014242, 16451855, 56425803, -32206129, -2277268, -14817886, 10760489, -5439086, 8169144, -12954135, 9923692, -780226, 1568250, -5178620, 5604683, -1040558],
                    [137150220, 48809965, -17993914, -6889762, -6926713, 4210878, -658767312, -18148858, 16451855, 1855262222, 24721745, 201871913, -660693557, 231408901, 30633743, -180352874, 132249274, -2277268, -57740616, 71876303, -12637279, -429229739, 48379326, 4824325],
                    [382769528, -13507072, 14415717, 375865711, 186409246, -16121287, 482314128, 213953, 56425803, 24721745, 605950703, 16966, -231408901, 33546321, -57544103, -314849063, 234640992, 14817886, -319400446, 70507462, -8644719, -399960415, 38561593, -5765006],
                    [-14177951, -16699151, -15243913, 8734992, 18026121, 12729100, 51367577, -57182885, -32206129, 201871913, 16966, 70914943, 30633743, 57544103, -34728266, -3961807, -12387087, 10760489, -1130967, 9102439, -12515566, 290355, 3088978, -385913],
                    [-429229739, -48379326, 4824325, -57740616, -71876303, -12637279, -180352874, -132249274, -2277268, -660693557, -231408901, 30633743, 1855262222, -24721745, 201871913, -658767312, 18148858, 16451855, -6889762, 6926713, 4210878, 137150220, -48809965, -17993914],
                    [399960415, 38561593, 5765006, 319400446, 70507462, 8644719, 314849063, 234640992, -14817886, 231408901, 33546321, 57544103, -24721745, 605950703, -16966, -482314128, 213953, -56425803, -375865711, 186409246, 16121287, -382769528, -13507072, -14415717],
                    [290355, -3088978, -385913, -1130967, -9102439, -12515566, -3961807, 12387087, 10760489, 30633743, -57544103, -34728266, 201871913, -16966, 70914943, 51367577, 57182885, -32206129, 8734992, -18026121, 12729100, -14177951, 16699151, -15243913],
                    [-589882445, -42416706, -912501, -531087801, -179251491, 2612103, -333554120, -242147543, -5439086, -180352874, -314849063, -3961807, -658767312, -482314128, 51367577, 2061119029, -171150937, 200752193, -286881138, -101744764, 10419027, 519984668, -34730934, -797746],
                    [286821341, 25289211, 812113, 270832371, 95175586, 1256151, 242147543, 99760184, 8169144, 132249274, 234640992, -12387087, 18148858, 213953, 57182885, -171150937, 477534335, -52006, -424818796, -54671572, -56208923, -353598917, 52971770, 7554772],
                    [-5178620, -5604683, -1040558, 9923692, 780226, 1568250, -5439086, -8169144, -12954135, -2277268, 14817886, 10760489, 16451855, -56425803, -32206129, 200752193, -52006, 60014242, 46923563, 49023758, -29107650, -10102497, -4266734, 2730135],
                    [-580905131, -30397844, -5643989, -498423100, -166369182, 2372180, -531087801, -270832371, 9923692, -57740616, -319400446, -1130967, -6889762, -375865711, 8734992, -286881138, -424818796, 46923563, 2265946781, -193737414, 200510968, -301022509, 132034151, 60240601],
                    [172118240, 17326084, 4438634, 166369182, 46462597, -399035, 179251491, 95175586, -780226, 71876303, 70507462, 9102439, 6926713, 186409246, -18026121, -101744764, -54671572, 49023758, -193737414, 342214455, -88043, -301009289, -103105222, -44914518],
                    [-3291285, -4404031, -2657425, 2372180, 399035, 1044922, 2612103, -1256151, 1568250, -12637279, -8644719, -12515566, 4210878, 16121287, 12729100, 10419027, -56208923, -29107650, 200510968, -88043, 54964412, 9745847, 41473742, -26314692],
                    [-551292195, -56518744, 5339208, -580905131, -172118240, -3291285, -589882445, -286821341, -5178620, -429229739, -399960415, 290355, 137150220, -382769528, -14177951, 519984668, -353598917, -10102497, -301022509, -301009289, 9745847, 1793278189, -223595374, 200935059],
                    [56518744, 18388647, -7646605, 30397844, 17326084, 4404031, 42416706, 25289211, 5604683, 48379326, 38561593, 3088978, -48809965, -13507072, 16699151, -34730934, 52971770, -4266734, 132034151, -103105222, 41473742, -223595374, 149370867, -94001],
                    [5339208, 7646605, 10620471, -5643989, -4438634, -2657425, -912501, -812113, -1040558, 4824325, -5765006, -385913, -17993914, -14415717, -15243913, -797746, 7554772, 2730135, 60240601, -44914518, -26314692, 200935059, -94001, 33536939],
                ],
            },
            {
                "step": 46,
                "Q": [
                    [1570056713, 794789710, 198436603, 261887414, 356819472, -159948974, 125034307, 741290743, -119266253, -282735331, 965373167, -76413194, -322145806, 812898555, 23701622, -689415370, 457307308, 39709141, -540921354, 178691278, 46857127, -142663403, 9112262, 65688148],
                    [794789710, 1321639625, 31990, -400213195, -794567966, -392567221, -22818097, -180311988, -220253758, -7328324, 271960502, -167602734, -20777684, 517753680, -7122520, -239116844, 319936534, 75920519, -147504710, -41463398, 88800494, -9112262, -132822954, 57333250],
                    [198436603, 31990, 630022168, -17189008, -178942127, -154015297, 145048439, 214952127, -519149507, 43064212, 162885329, -370797811, -26914940, 47984, 15700804, 1974523, -123744161, 380656322, 134031642, -247214534, 282358097, 65688148, -57333250, -177724272],
                    [261887414, -400213195, -17189008, 1932525792, 1669644590, 199261949, 285386295, 571226948, -192721762, -141671075, 977116823, -115677735, -198411523, 978214353, -68355020, -624734668, 819435615, -5155772, -988302846, 580755136, 32346605, -540921354, 147504710, 134031642],
                    [356819472, -794567966, -178942127, 1669644590, 3346597532, 122627, -529159083, -763395265, -595937440, -196982139, 171031607, -306185685, -163617471, 422025519, -258090492, -437377526, 667178709, -45401078, -580755136, 522406159, 106531425, -178691278, -41463398, 247214534],
                    [-159948974, -392567221, -154015297, 199261949, 122627, 885609304, 175934671, 84690330, -78344901, 108902484, 104202143, -421675272, 63602204, 240231683, -527012299, -31083582, 93138970, -213867627, 32346605, -106531425, 351300912, 46857127, -88800494, 282358097],
                    [125034307, -22818097, 145048439, 285386295, -529159083, 175934671, 1540829837, 1486244340, 200148537, 8733942, 770186142, 33402814, -297013993, 755047256, 55270371, -323488827, 531909743, -5376621, -624734668, 437377526, -31083582, -689415370, 239116844, 1974523],
                    [741290743, -180311988, 214952127, 571226948, -763395265, 84690330, 1486244340, 4190669334, 144252, -567546972, 20349049, -281464167, -421835001, 321639066, -85779437, -531909743, 286348972, -239021236, -819435615, 667178709, -93138970, -457307308, 319936534, 123744161],
                    [-119266253, -220253758, -519149507, -192721762, -595937440, -78344901, 200148537, 144252, 1056009537, 175441227, 143290267, 133724088, 102984939, 66209704, -227450102, -5376621, 239021236, -565174017, -5155772, 45401078, -213867627, 39709141, -75920519, 380656322],
                    [-282735331, -7328324, 43064212, -141671075, -196982139, 108902484, 8733942, -567546972, 175441227, 1708167473, 407521487, 199751158, -442547912, 569914695, 90506797, -297013993, 421835001, 102984939, -198411523, 163617471, 63602204, -322145806, 20777684, -26914940],
                    [965373167, 271960502, 162885329, 977116823, 171031607, 104202143, 770186142, 20349049, 143290267, 407521487, 4365244310, 48800, -569914695, 224916468, -197089815, -755047256, 321639066, -66209704, -978214353, 422025519, -240231683, -812898555, 517753680, -47984],
                    [-76413194, -167602734, -370797811, -115677735, -306185685, -421675272, 33402814, -281464167, 133724088, 199751158, 48800, 1080731180, 90506797, 197089815, 164500620, 55270371, 85779437, -227450102, -68355020, 258090492, -527012299, 23701622, 7122520, 15700804],
                    [-322145806, -20777684, -26914940, -198411523, -163617471, 63602204, -297013993, -421835001, 102984939, -442547912, -569914695, 90506797, 1708167473, -407521487, 199751158, 8733942, 567546972, 175441227, -141671075, 196982139, 108902484, -282735331, 7328324, 43064212],
                    [812898555, 517753680, 47984, 978214353, 422025519, 240231683, 755047256, 321639066, 66209704, 569914695, 224916468, 197089815, -407521487, 4365244310, -48800, -770186142, 20349049, -143290267, -977116823, 171031607, -104202143, -965373167, 271960502, -162885329],
                    [23701622, -7122520, 15700804, -68355020, -258090492, -527012299, 55270371, -85779437, -227450102, 90506797, -197089815, 164500620, 199751158, -48800, 1080731180, 33402814, 281464167, 133724088, -115677735, 306185685, -421675272, -76413194, 167602734, -370797811],
                    [-689415370, -239116844, 1974523, -624734668, -437377526, -31083582, -323488827, -531909743, -5376621, -297013993, -755047256, 55270371, 8733942, -770186142, 33402814, 1540829837, -1486244340, 200148537, 285386295, 529159083, 175934671, 125034307, 22818097, 145048439],
                    [457307308, 319936534, -123744161, 819435615, 667178709, 93138970, 531909743, 286348972, 239021236, 421835001, 321639066, 85779437, 567546972, 20349049, 281464167, -1486244340, 4190669334, -144252, -571226948, -763395265, -84690330, -741290743, -180311988, -214952127],
                    [39709141, 75920519, 380656322, -5155772, -45401078, -213867627, -5376621, -239021236, -565174017, 102984939, -66209704, -227450102, 175441227, -143290267, 133724088, 200148537, -144252, 1056009537, -192721762, 595937440, -78344901, -119266253, 220253758, -519149507],
                    [-540921354, -147504710, 134031642, -988302846, -580755136, 32346605, -624734668, -819435615, -5155772, -198411523, -978214353, -68355020, -141671075, -977116823, -115677735, 285386295, -571226948, -192721762, 1932525792, -1669644590, 199261949, 261887414, 400213195, -17189008],
                    [178691278, -41463398, -247214534, 580755136, 522406159, -106531425, 437377526, 667178709, 45401078, 163617471, 422025519, 258090492, 196982139, 171031607, 306185685, 529159083, -763395265, 595937440, -1669644590, 3346597532, -122627, -356819472, -794567966, 178942127],
                    [46857127, 88800494, 282358097, 32346605, 106531425, 351300912, -31083582, -93138970, -213867627, 63602204, -240231683, -527012299, 108902484, -104202143, -421675272, 175934671, -84690330, -78344901, 199261949, -122627, 885609304, -159948974, 392567221, -154015297],
                    [-142663403, -9112262, 65688148, -540921354, -178691278, 46857127, -689415370, -457307308, 39709141, -322145806, -812898555, 23701622, -282735331, -965373167, -76413194, 125034307, -741290743, -119266253, 261887414, -356819472, -159948974, 1570056713, -794789710, 198436603],
                    [9112262, -132822954, -57333250, 147504710, -41463398, -88800494, 239116844, 319936534, -75920519, 20777684, 517753680, 7122520, 7328324, 271960502, 167602734, 22818097, -180311988, 220253758, 400213195, -794567966, 392567221, -794789710, 1321639625, -31990],
                    [65688148, 57333250, -177724272, 134031642, 247214534, 282358097, 1974523, 123744161, 380656322, -26914940, -47984, 15700804, 43064212, -162885329, -370797811, 145048439, -214952127, -519149507, -17189008, 178942127, -154015297, 198436603, -31990, 630022168],
                ],
            },
        ],
        "lower": 94552898,
        "scalar": 1000000,
        "mesh": 1024,
    },
    "6": {
        "weight": 1000,
        "h": 0,
        "grids": [
            {
                "step": 20,
                "Q": [
                    [1751083260, 271859761, 179425462, -875145495, 203474932, -7473196, 811494821, 214359187, -23527084, -198976497, 302410386, -2844484, -317631165, 275382421, -4159274, -389523258, 198506129, -6992000, -418694073, 121951372, -2029503, -364613925, 44215691, 7216996],
                    [271859761, 176807101, 190869, -244396943, -124511790, -40319126, 115170965, 34990361, -2145555, -19548930, -13845858, -10830112, -39079474, 31135006, -3912695, -27412824, 21319802, -6508904, -14499462, 13335641, -2772231, -44215691, 19002592, 8161003],
                    [179425462, 190869, 26986961, 72518096, 39015354, -20373235, -20315957, -4434553, 623263, 193392, 8248691, -12034481, 3043020, 5062035, 77883, 1043133, 3449665, -2194729, -8917675, 3804776, -2977016, 7216996, -8161003, 10683811],
                    [-875145495, -244396943, 72518096, 2871834414, 174369954, 179827433, -1349680526, 391366551, 57636210, 539539990, 171613446, -10793161, -74160361, 236135163, 9700480, -360276179, 183510748, 10923972, -330479284, 109948537, 1728207, -418694073, 14499462, -8917675],
                    [203474932, -124511790, 39015354, 174369954, 344223252, 147752, -942949, -92485118, -39027142, 49379248, 142321394, 9910237, -69238300, 33932439, -5867712, -125271659, 67699415, 1790111, -109948537, 33030246, -2197157, -121951372, 13335641, -3804776],
                    [-7473196, -40319126, -20373235, 179827433, 147752, 41067412, 28195224, 46848116, -20038974, -21511681, -10862100, 10345923, -2004857, 6712236, -11626701, 1644133, -873812, 2672864, 1728207, 2197157, 739966, -2029503, 2772231, -2977016],
                    [811494821, 115170965, -20315957, -1349680526, -942949, 28195224, 2723519816, 81558203, 180004312, -1468142081, 407025437, 49040897, 309559729, 129435183, -22265991, -277078560, 184658578, 2642835, -360276179, 125271659, 1644133, -389523258, 27412824, 1043133],
                    [214359187, 34990361, -4434553, 391366551, -92485118, 46848116, 81558203, 455808213, 90381, -110012176, -68865989, -45514396, -10946749, 174771013, 7478652, -184658578, 52393959, -5768945, -183510748, 67699415, 873812, -198506129, 21319802, -3449665],
                    [-23527084, -2145555, 623263, 57636210, -39027142, -20038974, 180004312, 90381, 43543385, 26078589, 47350558, -22364141, -19510676, -10660570, 9561469, 2642835, 5768945, -11927962, 10923972, -1790111, 2672864, -6992000, 6508904, -2194729],
                    [-198976497, -19548930, 193392, 539539990, 49379248, -21511681, -1468142081, -110012176, 26078589, 2556593907, -15523298, 180774395, -1347330845, 224726471, 37777721, 309559729, 10946749, -19510676, -74160361, 69238300, -2004857, -317631165, 39079474, 3043020],
                    [302410386, -13845858, 8248691, 171613446, 142321394, -10862100, 407025437, -68865989, 47350558, -15523298, 546365942, 29487, -224726471, -59099674, -48050343, -129435183, 174771013, 10660570, -236135163, 33932439, -6712236, -275382421, 31135006, -5062035],
                    [-2844484, -10830112, -12034481, -10793161, 9910237, 10345923, 49040897, -45514396, -22364141, 180774395, 29487, 49598777, 37777721, 48050343, -24013531, -22265991, -7478652, 9561469, 9700480, 5867712, -11626701, -4159274, 3912695, 77883],
                    [-317631165, -39079474, 3043020, -74160361, -69238300, -2004857, 309559729, -10946749, -19510676, -1347330845, -224726471, 37777721, 2556593907, 15523298, 180774395, -1468142081, 110012176, 26078589, 539539990, -49379248, -21511681, -198976497, 19548930, 193392],
                    [275382421, 31135006, 5062035, 236135163, 33932439, 6712236, 129435183, 174771013, -10660570, 224726471, -59099674, 48050343, 15523298, 546365942, -29487, -407025437, -68865989, -47350558, -171613446, 142321394, 10862100, -302410386, -13845858, -8248691],
                    [-4159274, -3912695, 77883, 9700480, -5867712, -11626701, -22265991, 7478652, 9561469, 37777721, -48050343, -24013531, 180774395, -29487, 49598777, 49040897, 45514396, -22364141, -10793161, -9910237, 10345923, -2844484, 10830112, -12034481],
                    [-389523258, -27412824, 1043133, -360276179, -125271659, 1644133, -277078560, -184658578, 2642835, 309559729, -129435183, -22265991, -1468142081, -407025437, 49040897, 2723519816, -81558203, 180004312, -1349680526, 942949, 28195224, 811494821, -115170965, -20315957],
                    [198506129, 21319802, 3449665, 183510748, 67699415, -873812, 184658578, 52393959, 5768945, 10946749, 174771013, -7478652, 110012176, -68865989, 45514396, -81558203, 455808213, -90381, -391366551, -92485118, -46848116, -214359187, 34990361, 4434553],
                    [-6992000, -6508904, -2194729, 10923972, 1790111, 2672864, 2642835, -5768945, -11927962, -19510676, 10660570, 9561469, 26078589, -47350558, -22364141, 180004312, -90381, 43543385, 57636210, 39027142, -20038974, -23527084, 2145555, 623263],
                    [-418694073, -14499462, -8917675, -330479284, -109948537, 1728207, -360276179, -183510748, 10923972, -74160361, -236135163, 9700480, 539539990, -171613446, -10793161, -1349680526, -391366551, 57636210, 2871834414, -174369954, 179827433, -875145495, 244396943, 72518096],
                    [121951372, 13335641, 3804776, 109948537, 33030246, 2197157, 125271659, 67699415, -1790111, 69238300, 33932439, 5867712, -49379248, 142321394, -9910237, 942949, -92485118, 39027142, -174369954, 344223252, -147752, -203474932, -124511790, -39015354],
                    [-2029503, -2772231, -2977016, 1728207, -2197157, 739966, 1644133, 873812, 2672864, -2004857, -6712236, -11626701, -21511681, 10862100, 10345923, 28195224, -46848116, -20038974, 179827433, -147752, 41067412, -7473196, 40319126, -20373235],
                    [-364613925, -44215691, 7216996, -418694073, -121951372, -2029503, -389523258, -198506129, -6992000, -317631165, -275382421, -4159274, -198976497, -302410386, -2844484, 811494821, -214359187, -23527084, -875145495, -203474932, -7473196, 1751083260, -271859761, 180204099],
                    [44215691, 19002592, -8161003, 14499462, 13335641, 2772231, 27412824, 21319802, 6508904, 39079474, 31135006, 3912695, 19548930, -13845858, 10830112, -115170965, 34990361, 2145555, 244396943, -124511790, 40319126, -271859761, 176807101, -190869],
                    [7216996, 8161003, 10683811, -8917675, -3804776, -2977016, 1043133, -3449665, -2194729, 3043020, -5062035, 77883, 193392, -8248691, -12034481, -20315957, 4434553, 623263, 72518096, -39015354, -20373235, 180204099, -190869, 26986961],
                ],
            },
            {
                "step": 46,
                "Q": [
                    [2149390955, 960629691, 177538305, 405215141, 548501185, -157154793, 117510632, 1065222661, -130879609, -284169367, 1396333729, -79597704, -321614673, 1206529322, 33340094, -913439732, 643643128, 40488378, -897734122, 269082134, 32087299, -271540734, 83008498, 81991858],
                    [960629691, 1596069381, -60619, -367516960, -981518046, -402253771, 34376677, -189975096, -258312189, 12057644, 429023717, -176326089, -22521214, 807986715, -6510028, -304794172, 444847931, 72768265, -276952767, -30150000, 86483029, -83008498, -133121671, 69220201],
                    [177538305, -60619, 596886970, -2601126, -173378118, -155381069, 131964292, 238721871, -524055901, 22176919, 189909187, -375096915, -22628696, -3304555, 104915399, -9703655, -113192445, 354183819, 117846359, -229689376, 245180364, 81991858, -69220201, -180753251],
                    [405215141, -367516960, -2601126, 2599559365, 1772447217, 177940302, 362535488, 962876928, -142393163, -103901321, 1513822711, -104560037, -132236152, 1509142685, -24295527, -754983064, 1164244191, 16443026, -1483354153, 768995993, 14166385, -897734122, 276952767, 117846359],
                    [548501185, -981518046, -173378118, 1772447217, 3957256970, -27203, -531815666, -869771164, -548475139, -178038518, 193747587, -342084127, -121183823, 575982573, -245476028, -499495608, 883632729, -34262356, -768995993, 606728223, 88202483, -269082134, -30150000, 229689376],
                    [-157154793, -402253771, -155381069, 177940302, -27203, 857212060, 176911967, 70042435, -72756518, 79899738, 157296567, -412715120, 40495001, 287344716, -580130055, -26195477, 98587988, -94468310, 14166385, -88202483, 309815332, 32087299, -86483029, 245180364],
                    [117510632, 34376677, 131964292, 362535488, -531815666, 176911967, 1433761194, 1247606987, 178268848, 242718192, 1007380980, 79126147, -180712552, 961728086, 70408550, -284653591, 657832950, 23958269, -754983064, 499495608, -26195477, -913439732, 304794172, -9703655],
                    [1065222661, -189975096, 238721871, 962876928, -869771164, 70042435, 1247606987, 5265418414, 7777, -454696423, 122789530, -243016895, -352491975, 411681201, -137566378, -657832950, 389663015, -232686747, -1164244191, 883632729, -98587988, -643643128, 444847931, 113192445],
                    [-130879609, -258312189, -524055901, -142393163, -548475139, -72756518, 178268848, 7777, 1117846382, 117937472, 100257733, 122533332, 70854492, 140632427, -283105311, 23958269, 232686747, -646152332, 16443026, 34262356, -94468310, 40488378, -72768265, 354183819],
                    [-284169367, 12057644, 22176919, -103901321, -178038518, 79899738, 242718192, -454696423, 117937472, 1034684450, 274574687, 178274161, -238875693, 512843754, 76726346, -180712552, 352491975, 70854492, -132236152, 121183823, 40495001, -321614673, 22521214, -22628696],
                    [1396333729, 429023717, 189909187, 1513822711, 193747587, 157296567, 1007380980, 122789530, 100257733, 274574687, 6206593419, -2224, -512843754, 368065013, -188769782, -961728086, 411681201, -140632427, -1509142685, 575982573, -287344716, -1206529322, 807986715, 3304555],
                    [-79597704, -176326089, -375096915, -104560037, -342084127, -412715120, 79126147, -243016895, 122533332, 178274161, -2224, 1216402223, 76726346, 188769782, 87177658, 70408550, 137566378, -283105311, -24295527, 245476028, -580130055, 33340094, 6510028, 104915399],
                    [-321614673, -22521214, -22628696, -132236152, -121183823, 40495001, -180712552, -352491975, 70854492, -238875693, -512843754, 76726346, 1034684450, -274574687, 178274161, 242718192, 454696423, 117937472, -103901321, 178038518, 79899738, -284169367, -12057644, 22176919],
                    [1206529322, 807986715, -3304555, 1509142685, 575982573, 287344716, 961728086, 411681201, 140632427, 512843754, 368065013, 188769782, -274574687, 6206593419, 2224, -1007380980, 122789530, -100257733, -1513822711, 193747587, -157296567, -1396333729, 429023717, -189909187],
                    [33340094, -6510028, 104915399, -24295527, -245476028, -580130055, 70408550, -137566378, -283105311, 76726346, -188769782, 87177658, 178274161, 2224, 1216402223, 79126147, 243016895, 122533332, -104560037, 342084127, -412715120, -79597704, 176326089, -375096915],
                    [-913439732, -304794172, -9703655, -754983064, -499495608, -26195477, -284653591, -657832950, 23958269, -180712552, -961728086, 70408550, 242718192, -1007380980, 79126147, 1433761194, -1247606987, 178268848, 362535488, 531815666, 176911967, 117510632, -34376677, 131964292],
                    [643643128, 444847931, -113192445, 1164244191, 883632729, 98587988, 657832950, 389663015, 232686747, 352491975, 411681201, 137566378, 454696423, 122789530, 243016895, -1247606987, 5265418414, -7777, -962876928, -869771164, -70042435, -1065222661, -189975096, -238721871],
                    [40488378, 72768265, 354183819, 16443026, -34262356, -94468310, 23958269, -232686747, -646152332, 70854492, -140632427, -283105311, 117937472, -100257733, 122533332, 178268848, -7777, 1117846382, -142393163, 548475139, -72756518, -130879609, 258312189, -524055901],
                    [-897734122, -276952767, 117846359, -1483354153, -768995993, 14166385, -754983064, -1164244191, 16443026, -132236152, -1509142685, -24295527, -103901321, -1513822711, -104560037, 362535488, -962876928, -142393163, 2599559365, -1772447217, 177940302, 405215141, 367516960, -2601126],
                    [269082134, -30150000, -229689376, 768995993, 606728223, -88202483, 499495608, 883632729, 34262356, 121183823, 575982573, 245476028, 178038518, 193747587, 342084127, 531815666, -869771164, 548475139, -1772447217, 3957256970, 27203, -548501185, -981518046, 173378118],
                    [32087299, 86483029, 245180364, 14166385, 88202483, 309815332, -26195477, -98587988, -94468310, 40495001, -287344716, -580130055, 79899738, -157296567, -412715120, 176911967, -70042435, -72756518, 177940302, 27203, 857212060, -157154793, 402253771, -155381069],
                    [-271540734, -83008498, 81991858, -897734122, -269082134, 32087299, -913439732, -643643128, 40488378, -321614673, -1206529322, 33340094, -284169367, -1396333729, -79597704, 117510632, -1065222661, -130879609, 405215141, -548501185, -157154793, 2149390955, -960629691, 177538305],
                    [83008498, -133121671, -69220201, 276952767, -30150000, -86483029, 304794172, 444847931, -72768265, 22521214, 807986715, 6510028, -12057644, 429023717, 176326089, -34376677, -189975096, 258312189, 367516960, -981518046, 402253771, -960629691, 1596069381, 60619],
                    [81991858, 69220201, -180753251, 117846359, 229689376, 245180364, -9703655, 113192445, 354183819, -22628696, 3304555, 104915399, 22176919, -189909187, -375096915, 131964292, -238721871, -524055901, -2601126, 173378118, -155381069, 177538305, 60619, 596886970],
                ],
            },
        ],
        "lower": 94849548,
        "scalar": 1000000,
        "mesh": 1024,
    },
    "7": {
        "weight": 1000,
        "h": 0,
        "grids": [
            {
                "step": 20,
                "Q": [
                    [1984790157, 285804189, 165616145, -790976185, 278246740, -5566804, 441557351, 225739696, -21393904, -336276922, 286215295, -1732851, -297077573, 232711124, -5540208, -315469078, 171651819, -5706915, -354479615, 113067656, -1179415, -333602254, 40831135, 6809759],
                    [285804189, 200123376, 0, -232862913, -138621789, -38654127, 87539445, 24676286, -6335642, -40497099, -10309302, -8312763, -27310506, 23037612, -5890756, -19183700, 22321240, -6223399, -14483821, 16535593, -1302454, -40831135, 19849956, 8425234],
                    [165616145, 0, 24552622, 57494413, 33107688, -15918258, -15465168, 408105, -2833365, 4487355, 6692602, -10051339, 1631278, 6179983, -2131543, -324327, 5133789, -1895383, -7926459, 2358354, -1849330, 6809759, -8425234, 10821614],
                    [-790976185, -232862913, 57494413, 2707743989, 189013478, 165620037, -1150926717, 392270688, 42752182, 406111059, 166455796, -10317668, -215663475, 222448446, 9525142, -301226572, 157151202, 6941774, -298764355, 88615674, 57282, -354479615, 14483821, -7926459],
                    [278246740, -138621789, 33107688, 189013478, 411720384, 0, -106082550, -101862896, -34794117, 27547911, 120517093, 2956152, -82464988, 30319169, -3356127, -104945115, 53746144, -310617, -88615674, 29917829, -4039064, -113067656, 16535593, -2358354],
                    [-5566804, -38654127, -15918258, 165620037, 0, 33891966, 29626651, 38312629, -14086769, -19438227, -4424474, 5588452, 233168, 3799619, -8742458, 1544568, 137366, 298333, 57282, 4039064, 751133, -1179415, 1302454, -1849330],
                    [441557351, 87539445, -15465168, -1150926717, -106082550, 29626651, 2585031429, 99597266, 165620765, -1193298156, 344485937, 30846196, 206446326, 123462048, -14689406, -272206407, 149453152, 1538088, -301226572, 104945115, 1544568, -315469078, 19183700, -324327],
                    [225739696, 24676286, 408105, 392270688, -101862896, 38312629, 99597266, 503766126, 0, -190982970, -79864967, -37469500, -48638503, 150482213, 3774036, -149453152, 38772796, -4194228, -157151202, 53746144, -137366, -171651819, 22321240, -5133789],
                    [-21393904, -6335642, -2833365, 42752182, -34794117, -14086769, 165620765, 0, 36232282, 29326715, 37506761, -14547054, -13044441, -5967915, 5921328, 1538088, 4194228, -9242489, 6941774, 310617, 298333, -5706915, 6223399, -1895383],
                    [-336276922, -40497099, 4487355, 406111059, 27547911, -19438227, -1193298156, -190982970, 29326715, 2502544150, 24045803, 165618350, -1072774969, 242645883, 28023213, 206446326, 48638503, -13044441, -215663475, 82464988, 233168, -297077573, 27310506, 1631278],
                    [286215295, -10309302, 6692602, 166455796, 120517093, -4424474, 344485937, -79864967, 37506761, 24045803, 554739790, 0, -242645883, -67846021, -37710856, -123462048, 150482213, 5967915, -222448446, 30319169, -3799619, -232711124, 23037612, -6179983],
                    [-1732851, -8312763, -10051339, -10317668, 2956152, 5588452, 30846196, -37469500, -14547054, 165618350, 0, 38079440, 28023213, 37710856, -14571645, -14689406, -3774036, 5921328, 9525142, 3356127, -8742458, -5540208, 5890756, -2131543],
                    [-297077573, -27310506, 1631278, -215663475, -82464988, 233168, 206446326, -48638503, -13044441, -1072774969, -242645883, 28023213, 2502544150, -24045803, 165618350, -1193298156, 190982970, 29326715, 406111059, -27547911, -19438227, -336276922, 40497099, 4487355],
                    [232711124, 23037612, 6179983, 222448446, 30319169, 3799619, 123462048, 150482213, -5967915, 242645883, -67846021, 37710856, -24045803, 554739790, 0, -344485937, -79864967, -37506761, -166455796, 120517093, 4424474, -286215295, -10309302, -6692602],
                    [-5540208, -5890756, -2131543, 9525142, -3356127, -8742458, -14689406, 3774036, 5921328, 28023213, -37710856, -14571645, 165618350, 0, 38079440, 30846196, 37469500, -14547054, -10317668, -2956152, 5588452, -1732851, 8312763, -10051339],
                    [-315469078, -19183700, -324327, -301226572, -104945115, 1544568, -272206407, -149453152, 1538088, 206446326, -123462048, -14689406, -1193298156, -344485937, 30846196, 2585031429, -99597266, 165620765, -1150926717, 106082550, 29626651, 441557351, -87539445, -15465168],
                    [171651819, 22321240, 5133789, 157151202, 53746144, 137366, 149453152, 38772796, 4194228, 48638503, 150482213, -3774036, 190982970, -79864967, 37469500, -99597266, 503766126, 0, -392270688, -101862896, -38312629, -225739696, 24676286, -408105],
                    [-5706915, -6223399, -1895383, 6941774, -310617, 298333, 1538088, -4194228, -9242489, -13044441, 5967915, 5921328, 29326715, -37506761, -14547054, 165620765, 0, 36232282, 42752182, 34794117, -14086769, -21393904, 6335642, -2833365],
                    [-354479615, -14483821, -7926459, -298764355, -88615674, 57282, -301226572, -157151202, 6941774, -215663475, -222448446, 9525142, 406111059, -166455796, -10317668, -1150926717, -392270688, 42752182, 2707743989, -189013478, 165620037, -790976185, 232862913, 57494413],
                    [113067656, 16535593, 2358354, 88615674, 29917829, 4039064, 104945115, 53746144, 310617, 82464988, 30319169, 3356127, -27547911, 120517093, -2956152, 106082550, -101862896, 34794117, -189013478, 411720384, 0, -278246740, -138621789, -33107688],
                    [-1179415, -1302454, -1849330, 57282, -4039064, 751133, 1544568, -137366, 298333, 233168, -3799619, -8742458, -19438227, 4424474, 5588452, 29626651, -38312629, -14086769, 165620037, 0, 33891966, -5566804, 38654127, -15918258],
                    [-333602254, -40831135, 6809759, -354479615, -113067656, -1179415, -315469078, -171651819, -5706915, -297077573, -232711124, -5540208, -336276922, -286215295, -1732851, 441557351, -225739696, -21393904, -790976185, -278246740, -5566804, 1984790157, -285804189, 165616145],
                    [40831135, 19849956, -8425234, 14483821, 16535593, 1302454, 19183700, 22321240, 6223399, 27310506, 23037612, 5890756, 40497099, -10309302, 8312763, -87539445, 24676286, 6335642, 232862913, -138621789, 38654127, -285804189, 200123376, 0],
                    [6809759, 8425234, 10821614, -7926459, -2358354, -1849330, -324327, -5133789, -1895383, 1631278, -6179983, -2131543, 4487355, -6692602, -10051339, -15465168, -408105, -2833365, 57494413, -33107688, -15918258, 165616145, 0, 24552622],
                ],
            },
            {
                "step": 46,
                "Q": [
                    [2880484901, 999324987, 165618350, 546940896, 968725656, -110556621, 87483314, 1510655895, -109010492, -204645146, 1903373524, -52710824, -261805455, 1627852651, 38999328, -1227730829, 908215578, 32306680, -1443877294, 435168284, 23213255, -385470159, 154752716, 82935995],
                    [999324987, 1830100532, 0, -193887616, -1183429290, -400797251, 73493108, -223925626, -279269391, 27756964, 618302566, -165793492, -15730412, 1081313186, -13785220, -378358932, 573150976, 75802662, -401521658, -10666692, 76627319, -154752716, -144222690, 71175324],
                    [165618350, 0, 581042600, -57181045, -173175646, -157817973, 119587685, 260407435, -528676077, 14827163, 207574818, -361263021, -15858601, 23027833, 131556548, -14711875, -118479216, 333202666, 109782062, -218727423, 250667517, 82935995, -71175324, -193545053],
                    [546940896, -193887616, -57181045, 3149838398, 1772693380, 165617947, 482061176, 1254507591, -131327001, -105425157, 1934788112, -118552044, -111140356, 2024456101, -10177907, -687099401, 1555788487, 23377794, -1837441078, 1031236097, 24527292, -1443877294, 401521658, 109782062],
                    [968725656, -1183429290, -173175646, 1772693380, 4790639969, 0, -508998721, -894637898, -516610621, -138492349, 174060951, -390221872, -89033521, 817727510, -226247420, -579409894, 1179913425, -53496640, -1031236097, 772453018, 102361070, -435168284, -10666692, 218727423],
                    [-110556621, -400797251, -157817973, 165617947, 0, 839685405, 166373128, 50636032, -73014569, 58650391, 194226710, -421005316, 29002684, 285472413, -552212266, -23721370, 127241538, -58874722, 24527292, -102361070, 255031086, 23213255, -76627319, 250667517],
                    [87483314, 73493108, 119587685, 482061176, -508998721, 166373128, 1338382387, 1072554241, 165617947, 173975893, 1114389592, 94951202, -106987256, 1007631382, 72554362, -40797289, 718393289, 39133491, -687099401, 579409894, -23721370, -1227730829, 378358932, -14711875],
                    [1510655895, -223925626, 260407435, 1254507591, -894637898, 50636032, 1072554241, 6412220502, 0, -367949141, 291339689, -199308172, -283675004, 396648665, -200152423, -718393289, 572183178, -225324072, -1555788487, 1179913425, -127241538, -908215578, 573150976, 118479216],
                    [-109010492, -279269391, -528676077, -131327001, -516610621, -73014569, 165617947, 0, 1156111742, 83000110, 46054920, 126292359, 54654689, 226358083, -351753474, 39133491, 225324072, -627620557, 23377794, 53496640, -58874722, 32306680, -75802662, 333202666],
                    [-204645146, 27756964, 14827163, -105425157, -138492349, 58650391, 173975893, -367949141, 83000110, 756540718, 142272360, 165617033, -130777144, 434771663, 63481889, -106987256, 283675004, 54654689, -111140356, 89033521, 29002684, -261805455, 15730412, -15858601],
                    [1903373524, 618302566, 207574818, 1934788112, 174060951, 194226710, 1114389592, 291339689, 46054920, 142272360, 7868811894, 0, -434771663, 487479109, -167884561, -1007631382, 396648665, -226358083, -2024456101, 817727510, -285472413, -1627852651, 1081313186, -23027833],
                    [-52710824, -165793492, -361263021, -118552044, -390221872, -421005316, 94951202, -199308172, 126292359, 165617033, 0, 1267939075, 63481889, 167884561, 59669961, 72554362, 200152423, -351753474, -10177907, 226247420, -552212266, 38999328, 13785220, 131556548],
                    [-261805455, -15730412, -15858601, -111140356, -89033521, 29002684, -106987256, -283675004, 54654689, -130777144, -434771663, 63481889, 756540718, -142272360, 165617033, 173975893, 367949141, 83000110, -105425157, 138492349, 58650391, -204645146, -27756964, 14827163],
                    [1627852651, 1081313186, 23027833, 2024456101, 817727510, 285472413, 1007631382, 396648665, 226358083, 434771663, 487479109, 167884561, -142272360, 7868811894, 0, -1114389592, 291339689, -46054920, -1934788112, 174060951, -194226710, -1903373524, 618302566, -207574818],
                    [38999328, -13785220, 131556548, -10177907, -226247420, -552212266, 72554362, -200152423, -351753474, 63481889, -167884561, 59669961, 165617033, 0, 1267939075, 94951202, 199308172, 126292359, -118552044, 390221872, -421005316, -52710824, 165793492, -361263021],
                    [-1227730829, -378358932, -14711875, -687099401, -579409894, -23721370, -40797289, -718393289, 39133491, -106987256, -1007631382, 72554362, 173975893, -1114389592, 94951202, 1338382387, -1072554241, 165617947, 482061176, 508998721, 166373128, 87483314, -73493108, 119587685],
                    [908215578, 573150976, -118479216, 1555788487, 1179913425, 127241538, 718393289, 572183178, 225324072, 283675004, 396648665, 200152423, 367949141, 291339689, 199308172, -1072554241, 6412220502, 0, -1254507591, -894637898, -50636032, -1510655895, -223925626, -260407435],
                    [32306680, 75802662, 333202666, 23377794, -53496640, -58874722, 39133491, -225324072, -627620557, 54654689, -226358083, -351753474, 83000110, -46054920, 126292359, 165617947, 0, 1156111742, -131327001, 516610621, -73014569, -109010492, 279269391, -528676077],
                    [-1443877294, -401521658, 109782062, -1837441078, -1031236097, 24527292, -687099401, -1555788487, 23377794, -111140356, -2024456101, -10177907, -105425157, -1934788112, -118552044, 482061176, -1254507591, -131327001, 3149838398, -1772693380, 165617947, 546940896, 193887616, -57181045],
                    [435168284, -10666692, -218727423, 1031236097, 772453018, -102361070, 579409894, 1179913425, 53496640, 89033521, 817727510, 226247420, 138492349, 174060951, 390221872, 508998721, -894637898, 516610621, -1772693380, 4790639969, 0, -968725656, -1183429290, 173175646],
                    [23213255, 76627319, 250667517, 24527292, 102361070, 255031086, -23721370, -127241538, -58874722, 29002684, -285472413, -552212266, 58650391, -194226710, -421005316, 166373128, -50636032, -73014569, 165617947, 0, 839685405, -110556621, 400797251, -157817973],
                    [-385470159, -154752716, 82935995, -1443877294, -435168284, 23213255, -1227730829, -908215578, 32306680, -261805455, -1627852651, 38999328, -204645146, -1903373524, -52710824, 87483314, -1510655895, -109010492, 546940896, -968725656, -110556621, 2880484901, -999324987, 165618350],
                    [154752716, -144222690, -71175324, 401521658, -10666692, -76627319, 378358932, 573150976, -75802662, 15730412, 1081313186, 13785220, -27756964, 618302566, 165793492, -73493108, -223925626, 279269391, 193887616, -1183429290, 400797251, -999324987, 1830100532, 0],
                    [82935995, 71175324, -193545053, 109782062, 218727423, 250667517, -14711875, 118479216, 333202666, -15858601, -23027833, 131556548, 14827163, -207574818, -361263021, 119587685, -260407435, -528676077, -57181045, 173175646, -157817973, 165618350, 0, 581042600],
                ],
            },
        ],
        "lower": 95165324,
        "scalar": 999980,
        "mesh": 1024,
    },
    "8": {
        "weight": 1000,
        "h": 0,
        "grids": [
            {
                "step": 20,
                "Q": [
                    [2025867271, 386050028, 159204283, -1424690621, 132905880, -15491813, 571014563, 119708660, -24565865, -567322315, 141119359, -6971480, -18237987, 122972096, -10680559, -140384067, 110861218, -6806036, -484528832, 67689441, 2018935, 36275168, 9262152, 7542254],
                    [386050028, 296127201, 0, -380554529, -210996797, -42525552, 90549733, 2404158, -12628070, -55397171, -32142231, -13276422, -5272960, 6256927, -9807892, -1869946, 26216814, -6277770, -26389336, 24406563, 97495, -9262152, 20417575, 9830783],
                    [159204283, 0, 27706491, 74151849, 25944647, -11132238, -10972312, 6505339, -8871977, 3255061, 13094096, -13260803, 31023, 9904588, -6283471, -316048, 7310729, -1899772, -9014136, 505590, 2509240, 7542254, -9830783, 12051645],
                    [-1424690621, -380554529, 74151849, 2908748323, 148712890, 159196187, -1516518295, 280971683, 45339616, 816817046, 79425638, -713693, -309341440, 130225500, 15407362, -7242934, 87551374, 6956467, 19134003, 62772682, -2104800, -484528832, 26389336, -9014136],
                    [132905880, -210996797, 25944647, 148712890, 542103765, 0, -86359148, -230327147, -40237411, 5513654, 77846368, -639187, -29457168, -10138329, -7262652, -41893154, 17009624, -5762275, -62772682, 26532975, -4992817, -67689441, 24406563, -505590],
                    [-15491813, -42525552, -11132238, 159196187, 0, 32776275, 22353038, 40067131, -9601736, -16563724, -574776, -403054, 2506419, 4019553, -9686027, -153898, 3924163, -3337809, -2104800, 4992817, -992501, 2018935, -97495, 2509240],
                    [571014563, 90549733, -10972312, -1516518295, -86359148, 22353038, 2747024271, 39501396, 159194698, -1744082655, 279697575, 29394943, 620342030, 43635579, -14061985, -530164810, 79335461, 4924883, -7242934, 41893154, -153898, -140384067, 1869946, -316048],
                    [119708660, 2404158, 6505339, 280971683, -230327147, 40067131, 39501396, 655006759, 0, -183600182, -216010464, -36458166, 20964050, 102749026, 3175872, -79335461, 769108, -4533457, -87551374, 17009624, -3924163, -110861218, 26216814, -7310729],
                    [-24565865, -12628070, -8871977, 45339616, -40237411, -9601736, 159194698, 0, 38022691, 24737086, 37272450, -7109706, -12470967, -5167046, 2005394, 4924883, 4533457, -9478594, 6956467, 5762275, -3337809, -6806036, 6277770, -1899772],
                    [-567322315, -55397171, 3255061, 816817046, 5513654, -16563724, -1744082655, -183600182, 24737086, 2714927670, -45433011, 159204345, -1513225912, 157709936, 24314295, 620342030, -20964050, -12470967, -309341440, 29457168, 2506419, -18237987, 5272960, 31023],
                    [141119359, -32142231, 13094096, 79425638, 77846368, -574776, 279697575, -216010464, 37272450, -45433011, 649690306, 0, -157709936, -186078091, -31786148, -43635579, 102749026, 5167046, -130225500, -10138329, -4019553, -122972096, 6256927, -9904588],
                    [-6971480, -13276422, -13260803, -713693, -639187, -403054, 29394943, -36458166, -7109706, 159204345, 0, 38349338, 24314295, 31786148, -4268079, -14061985, -3175872, 2005394, 15407362, 7262652, -9686027, -10680559, 9807892, -6283471],
                    [-18237987, -5272960, 31023, -309341440, -29457168, 2506419, 620342030, 20964050, -12470967, -1513225912, -157709936, 24314295, 2714927670, 45433011, 159204345, -1744082655, 183600182, 24737086, 816817046, -5513654, -16563724, -567322315, 55397171, 3255061],
                    [122972096, 6256927, 9904588, 130225500, -10138329, 4019553, 43635579, 102749026, -5167046, 157709936, -186078091, 31786148, 45433011, 649690306, 0, -279697575, -216010464, -37272450, -79425638, 77846368, 574776, -141119359, -32142231, -13094096],
                    [-10680559, -9807892, -6283471, 15407362, -7262652, -9686027, -14061985, 3175872, 2005394, 24314295, -31786148, -4268079, 159204345, 0, 38349338, 29394943, 36458166, -7109706, -713693, 639187, -403054, -6971480, 13276422, -13260803],
                    [-140384067, -1869946, -316048, -7242934, -41893154, -153898, -530164810, -79335461, 4924883, 620342030, -43635579, -14061985, -1744082655, -279697575, 29394943, 2747024271, -39501396, 159194698, -1516518295, 86359148, 22353038, 571014563, -90549733, -10972312],
                    [110861218, 26216814, 7310729, 87551374, 17009624, 3924163, 79335461, 769108, 4533457, -20964050, 102749026, -3175872, 183600182, -216010464, 36458166, -39501396, 655006759, 0, -280971683, -230327147, -40067131, -119708660, 2404158, -6505339],
                    [-6806036, -6277770, -1899772, 6956467, -5762275, -3337809, 4924883, -4533457, -9478594, -12470967, 5167046, 2005394, 24737086, -37272450, -7109706, 159194698, 0, 38022691, 45339616, 40237411, -9601736, -24565865, 12628070, -8871977],
                    [-484528832, -26389336, -9014136, 19134003, -62772682, -2104800, -7242934, -87551374, 6956467, -309341440, -130225500, 15407362, 816817046, -79425638, -713693, -1516518295, -280971683, 45339616, 2908748323, -148712890, 159196187, -1424690621, 380554529, 74151849],
                    [67689441, 24406563, 505590, 62772682, 26532975, 4992817, 41893154, 17009624, 5762275, 29457168, -10138329, 7262652, -5513654, 77846368, 639187, 86359148, -230327147, 40237411, -148712890, 542103765, 0, -132905880, -210996797, -25944647],
                    [2018935, 97495, 2509240, -2104800, -4992817, -992501, -153898, -3924163, -3337809, 2506419, -4019553, -9686027, -16563724, 574776, -403054, 22353038, -40067131, -9601736, 159196187, 0, 32776275, -15491813, 42525552, -11132238],
                    [36275168, -9262152, 7542254, -484528832, -67689441, 2018935, -140384067, -110861218, -6806036, -18237987, -122972096, -10680559, -567322315, -141119359, -6971480, 571014563, -119708660, -24565865, -1424690621, -132905880, -15491813, 2025867271, -386050028, 159204283],
                    [9262152, 20417575, -9830783, 26389336, 24406563, -97495, 1869946, 26216814, 6277770, 5272960, 6256927, 9807892, 55397171, -32142231, 13276422, -90549733, 2404158, 12628070, 380554529, -210996797, 42525552, -386050028, 296127201, 0],
                    [7542254, 9830783, 12051645, -9014136, -505590, 2509240, -316048, -7310729, -1899772, 31023, -9904588, -6283471, 3255061, -13094096, -13260803, -10972312, -6505339, -8871977, 74151849, -25944647, -11132238, 159204283, 0, 27706491],
                ],
            },
            {
                "step": 46,
                "Q": [
                    [3467828963, 835078427, 159204345, 557002307, 1482058587, -43959193, 140800526, 1922190512, -55620418, -5043187, 2289337223, -23549617, -268967951, 1941591165, 30986646, -1067163410, 1218572375, 22034616, -1850328341, 777696205, 19006764, -974081530, 364626195, 78987994],
                    [835078427, 1975925406, 0, 128596016, -1384153939, -391136731, 115989479, -321791488, -291663621, 63418100, 817992703, -164802141, -14463828, 1341362108, -17076117, -348659442, 707115424, 67910320, -454419567, 14552130, 68243715, -364626195, -92596376, 76920922],
                    [159204345, 0, 552205846, -150981932, -178087100, -146110302, 115162463, 262167820, -527650798, 11156675, 224150170, -308088600, -7747549, 46857986, 107743717, -22823740, -97890376, 314167982, 99677488, -204730125, 220707932, 78987994, -76920922, -165167661],
                    [557002307, 128596016, -150981932, 3201508678, 1455326582, 159203465, 517652687, 1154226490, -149701229, -314796379, 1948499773, -133580603, -14241218, 2183151956, -20093579, -473686258, 1677318303, 27628097, -1634752629, 1096274711, 38168613, -1850328341, 454419567, 99677488],
                    [1482058587, -1384153939, -178087100, 1455326582, 5590665957, 0, -488701267, -928015064, -475664964, -83741082, -58830267, -403210101, -82572783, 962363097, -233005857, -442948640, 1445437894, -57398298, -1096274711, 1011594561, 102311075, -777696205, 14552130, 204730125],
                    [-43959193, -391136731, -146110302, 159203465, 0, 812580289, 155615156, 26779549, -78304431, 43889696, 195785154, -466267484, 26793285, 293144744, -465099175, -17141061, 119748715, -69226438, 38168613, -102311075, 261286325, 19006764, -68243715, 220707932],
                    [140800526, 115989479, 115162463, 517652687, -488701267, 155615156, 1093343983, 949719307, 159203465, -29631578, 1122597646, 106149778, -35457276, 861194114, 78792290, -129659333, 537116544, 32893960, -473686258, 442948640, -17141061, -1067163410, 348659442, -22823740],
                    [1922190512, -321791488, 262167820, 1154226490, -928015064, 26779549, 949719307, 7378522030, 0, -345052962, 281129861, -176875927, -243989543, 45945136, -249250387, -537116544, 665585623, -241681112, -1677318303, 1445437894, -119748715, -1218572375, 707115424, 97890376],
                    [-55620418, -291663621, -527650798, -149701229, -475664964, -78304431, 159203465, 0, 1185115420, 63660090, -2899447, 117978438, 48493506, 288539558, -407618304, 32893960, 241681112, -557687904, 27628097, 57398298, -69226438, 22034616, -67910320, 314167982],
                    [-5043187, 63418100, 11156675, -314796379, -83741082, 43889696, -29631578, -345052962, 63660090, 779855538, -35611891, 159202262, -104705936, 341009411, 53669386, -35457276, 243989543, 48493506, -14241218, 82572783, 26793285, -268967951, 14463828, -7747549],
                    [2289337223, 817992703, 224150170, 1948499773, -58830267, 195785154, 1122597646, 281129861, -2899447, -35611891, 9154589678, 0, -341009411, 356537159, -167154253, -861194114, 45945136, -288539558, -2183151956, 962363097, -293144744, -1941591165, 1341362108, -46857986],
                    [-23549617, -164802141, -308088600, -133580603, -403210101, -466267484, 106149778, -176875927, 117978438, 159202262, 0, 1301935771, 53669386, 167154253, 34782367, 78792290, 249250387, -407618304, -20093579, 233005857, -465099175, 30986646, 17076117, 107743717],
                    [-268967951, -14463828, -7747549, -14241218, -82572783, 26793285, -35457276, -243989543, 48493506, -104705936, -341009411, 53669386, 779855538, 35611891, 159202262, -29631578, 345052962, 63660090, -314796379, 83741082, 43889696, -5043187, -63418100, 11156675],
                    [1941591165, 1341362108, 46857986, 2183151956, 962363097, 293144744, 861194114, 45945136, 288539558, 341009411, 356537159, 167154253, 35611891, 9154589678, 0, -1122597646, 281129861, 2899447, -1948499773, -58830267, -195785154, -2289337223, 817992703, -224150170],
                    [30986646, -17076117, 107743717, -20093579, -233005857, -465099175, 78792290, -249250387, -407618304, 53669386, -167154253, 34782367, 159202262, 0, 1301935771, 106149778, 176875927, 117978438, -133580603, 403210101, -466267484, -23549617, 164802141, -308088600],
                    [-1067163410, -348659442, -22823740, -473686258, -442948640, -17141061, -129659333, -537116544, 32893960, -35457276, -861194114, 78792290, -29631578, -1122597646, 106149778, 1093343983, -949719307, 159203465, 517652687, 488701267, 155615156, 140800526, -115989479, 115162463],
                    [1218572375, 707115424, -97890376, 1677318303, 1445437894, 119748715, 537116544, 665585623, 241681112, 243989543, 45945136, 249250387, 345052962, 281129861, 176875927, -949719307, 7378522030, 0, -1154226490, -928015064, -26779549, -1922190512, -321791488, -262167820],
                    [22034616, 67910320, 314167982, 27628097, -57398298, -69226438, 32893960, -241681112, -557687904, 48493506, -288539558, -407618304, 63660090, 2899447, 117978438, 159203465, 0, 1185115420, -149701229, 475664964, -78304431, -55620418, 291663621, -527650798],
                    [-1850328341, -454419567, 99677488, -1634752629, -1096274711, 38168613, -473686258, -1677318303, 27628097, -14241218, -2183151956, -20093579, -314796379, -1948499773, -133580603, 517652687, -1154226490, -149701229, 3201508678, -1455326582, 159203465, 557002307, -128596016, -150981932],
                    [777696205, 14552130, -204730125, 1096274711, 1011594561, -102311075, 442948640, 1445437894, 57398298, 82572783, 962363097, 233005857, 83741082, -58830267, 403210101, 488701267, -928015064, 475664964, -1455326582, 5590665957, 0, -1482058587, -1384153939, 178087100],
                    [19006764, 68243715, 220707932, 38168613, 102311075, 261286325, -17141061, -119748715, -69226438, 26793285, -293144744, -465099175, 43889696, -195785154, -466267484, 155615156, -26779549, -78304431, 159203465, 0, 812580289, -43959193, 391136731, -146110302],
                    [-974081530, -364626195, 78987994, -1850328341, -777696205, 19006764, -1067163410, -1218572375, 22034616, -268967951, -1941591165, 30986646, -5043187, -2289337223, -23549617, 140800526, -1922190512, -55620418, 557002307, -1482058587, -43959193, 3467828963, -835078427, 159204345],
                    [364626195, -92596376, -76920922, 454419567, 14552130, -68243715, 348659442, 707115424, -67910320, 14463828, 1341362108, 17076117, -63418100, 817992703, 164802141, -115989479, -321791488, 291663621, -128596016, -1384153939, 391136731, -835078427, 1975925406, 0],
                    [78987994, 76920922, -165167661, 99677488, 204730125, 220707932, -22823740, 97890376, 314167982, -7747549, -46857986, 107743717, 11156675, -224150170, -308088600, 115162463, -262167820, -527650798, -150981932, 178087100, -146110302, 159204345, 0, 552205846],
                ],
            },
        ],
        "lower": 95479939,
        "scalar": 999978,
        "mesh": 1024,
    },
    "9": {
        "weight": 1000,
        "h": 0,
        "grids": [
            {
                "step": 20,
                "Q": [
                    [1951721493, 286332556, 173791783, -751339834, 257391055, -4464221, -118659429, 200007966, -10195382, -262251598, 158379035, -6871493, -209105419, 146288011, -5251058, -183486718, 108806951, -3056797, -222841256, 84915665, 481845, -204957087, 22481238, 4832245],
                    [286332556, 441459570, 0, -214262773, -350225487, -53340137, 3692214, -29091734, -21019646, -15584882, -50354757, -23371045, -25237360, -4516498, -15751475, -9093143, 49096356, -7720715, -6059508, 56248088, 1377810, -22481238, 19488714, 14006456],
                    [173791783, 0, 41196482, 42525922, 16134418, -7253372, -5046219, 20119565, -19267365, -1416142, 30172980, -24207425, 432074, 18269255, -14484045, 519102, 13900136, -2633124, -6525710, -4133418, 9054376, 4832245, -14006456, 18894330],
                    [-751339834, -214262773, 42525922, 2180860749, 95482701, 163028427, -681241713, 341711392, 28387146, -44299493, 173415709, 8143663, -181496514, 125443417, 9774624, -166962795, 87617868, 5783397, -131142489, 22590836, -380652, -222841256, 6059508, -6525710],
                    [257391055, -350225487, 16134418, 95482701, 982102827, 0, -78663428, -438148404, -59102566, -54102248, 59329692, -8923959, -48853159, -45092365, -19656872, -66192580, -23923157, -15028699, -22590836, 57623177, -8904043, -84915665, 56248088, 4133418],
                    [-4464221, -53340137, -7253372, 163028427, 0, 43300647, 5213825, 50421912, -8151544, -4290045, 6002257, -9178306, -633897, 7208020, -17655162, 600220, 10158209, -9116086, -380652, 8904043, -541144, 481845, -1377810, 9054376],
                    [-118659429, 3692214, -5046219, -681241713, -78663428, 5213825, 2085199191, -41557910, 163016342, -684409300, 260158903, 14124358, -68499433, 109157867, -3728156, -182011008, 79191205, 636239, -166962795, 66192580, 600220, -183486718, 9093143, 519102],
                    [200007966, -29091734, 20119565, 341711392, -438148404, 50421912, -41557910, 1158280064, 0, -140397330, -371657766, -39807411, -84199056, 112040921, 6619145, -79191205, -27124807, -8945968, -87617868, -23923157, -10158209, -108806951, 49096356, -13900136],
                    [-10195382, -21019646, -19267365, 28387146, -59102566, -8151544, 163016342, 0, 53381339, 7207128, 45793869, 786544, -3442014, -9658055, -328650, 636239, 8945968, -15171545, 5783397, 15028699, -9116086, -3056797, 7720715, -2633124],
                    [-262251598, -15584882, -1416142, -44299493, -54102248, -4290045, -684409300, -140397330, 7207128, 2069158466, -21096619, 162950263, -619308597, 188977717, 9667130, -68499433, 84199056, -3442014, -181496514, 48853159, -633897, -209105419, 25237360, 432074],
                    [158379035, -50354757, 30172980, 173415709, 59329692, 6002257, 260158903, -371657766, 45793869, -21096619, 1040677151, 0, -188977717, -260982115, -25887115, -109157867, 112040921, 9658055, -125443417, -45092365, -7208020, -146288011, -4516498, -18269255],
                    [-6871493, -23371045, -24207425, 8143663, -8923959, -9178306, 14124358, -39807411, 786544, 162950263, 0, 54527541, 9667130, 25887115, 9316647, -3728156, -6619145, -328650, 9774624, 19656872, -17655162, -5251058, 15751475, -14484045],
                    [-209105419, -25237360, 432074, -181496514, -48853159, -633897, -68499433, -84199056, -3442014, -619308597, -188977717, 9667130, 2069158466, 21096619, 162950263, -684409300, 140397330, 7207128, -44299493, 54102248, -4290045, -262251598, 15584882, -1416142],
                    [146288011, -4516498, 18269255, 125443417, -45092365, 7208020, 109157867, 112040921, -9658055, 188977717, -260982115, 25887115, 21096619, 1040677151, 0, -260158903, -371657766, -45793869, -173415709, 59329692, -6002257, -158379035, -50354757, -30172980],
                    [-5251058, -15751475, -14484045, 9774624, -19656872, -17655162, -3728156, 6619145, -328650, 9667130, -25887115, 9316647, 162950263, 0, 54527541, 14124358, 39807411, 786544, 8143663, 8923959, -9178306, -6871493, 23371045, -24207425],
                    [-183486718, -9093143, 519102, -166962795, -66192580, 600220, -182011008, -79191205, 636239, -68499433, -109157867, -3728156, -684409300, -260158903, 14124358, 2085199191, 41557910, 163016342, -681241713, 78663428, 5213825, -118659429, -3692214, -5046219],
                    [108806951, 49096356, 13900136, 87617868, -23923157, 10158209, 79191205, -27124807, 8945968, 84199056, 112040921, -6619145, 140397330, -371657766, 39807411, 41557910, 1158280064, 0, -341711392, -438148404, -50421912, -200007966, -29091734, -20119565],
                    [-3056797, -7720715, -2633124, 5783397, -15028699, -9116086, 636239, -8945968, -15171545, -3442014, 9658055, -328650, 7207128, -45793869, 786544, 163016342, 0, 53381339, 28387146, 59102566, -8151544, -10195382, 21019646, -19267365],
                    [-222841256, -6059508, -6525710, -131142489, -22590836, -380652, -166962795, -87617868, 5783397, -181496514, -125443417, 9774624, -44299493, -173415709, 8143663, -681241713, -341711392, 28387146, 2180860749, -95482701, 163028427, -751339834, 214262773, 42525922],
                    [84915665, 56248088, -4133418, 22590836, 57623177, 8904043, 66192580, -23923157, 15028699, 48853159, -45092365, 19656872, 54102248, 59329692, 8923959, 78663428, -438148404, 59102566, -95482701, 982102827, 0, -257391055, -350225487, -16134418],
                    [481845, 1377810, 9054376, -380652, -8904043, -541144, 600220, -10158209, -9116086, -633897, -7208020, -17655162, -4290045, -6002257, -9178306, 5213825, -50421912, -8151544, 163028427, 0, 43300647, -4464221, 53340137, -7253372],
                    [-204957087, -22481238, 4832245, -222841256, -84915665, 481845, -183486718, -108806951, -3056797, -209105419, -146288011, -5251058, -262251598, -158379035, -6871493, -118659429, -200007966, -10195382, -751339834, -257391055, -4464221, 1951721493, -286332556, 162958236],
                    [22481238, 19488714, -14006456, 6059508, 56248088, -1377810, 9093143, 49096356, 7720715, 25237360, -4516498, 15751475, 15584882, -50354757, 23371045, -3692214, -29091734, 21019646, 214262773, -350225487, 53340137, -286332556, 441459570, 0],
                    [4832245, 14006456, 18894330, -6525710, 4133418, 9054376, 519102, -13900136, -2633124, 432074, -18269255, -14484045, -1416142, -30172980, -24207425, -5046219, -20119565, -19267365, 42525922, -16134418, -7253372, 162958236, 0, 41196482],
                ],
            },
            {
                "step": 46,
                "Q": [
                    [4023738809, 578732887, 165911391, 11888371, 1885346984, 27492146, -39563611, 2155300609, 5834059, 375554735, 2360832151, 11936973, -144253123, 1869274018, 26324103, -976652162, 1209393136, 4952184, -1997983512, 965020092, 12319906, -1244722390, 528203792, 70426422],
                    [578732887, 2094723886, 0, 479443943, -1617456562, -383037868, 60124270, -469982416, -299020127, 131552880, 956480246, -165551190, 38475271, 1568632628, -16263909, -311109983, 773135274, 55731723, -484380353, 20203813, 64130619, -528203792, -43752401, 82340823],
                    [165911391, 0, 537789540, -245774815, -159421720, -145847834, 84610574, 250456117, -522805349, 15664219, 231328720, -274992055, -3567240, 57968426, 92645154, -17390473, -86990334, 294239560, 100359405, -188198133, 205218456, 70426422, -82340823, -143125300],
                    [11888371, 479443943, -245774815, 4091685501, 878977271, 165911639, 258981975, 998042945, -182888165, -728345550, 2037101413, -151547337, 180539915, 2394881230, -18278241, -334911257, 1667510943, 33952306, -1498277014, 984915366, 45750647, -1997983512, 484380353, 100359405],
                    [1885346984, -1617456562, -159421720, 878977271, 6157753995, 0, -440917409, -933469681, -420945395, -15162414, -444324413, -387372028, -29094270, 880110822, -239417616, -356629294, 1575590156, -57507434, -984915366, 1135168174, 92005689, -965020092, 20203813, 188198133],
                    [27492146, -383037868, -145847834, 165911639, 0, 784823460, 108364160, -3031689, -68048013, 41850236, 185929828, -486989720, 32698653, 297629618, -407113231, -6424828, 110326385, -66788569, 45750647, -92005689, 243447593, 12319906, -64130619, 205218456],
                    [-39563611, 60124270, 84610574, 258981975, -440917409, 108364160, 1424865350, 682819030, 165911639, -506133134, 838788584, 75130361, -58950176, 638799315, 59404657, 243236302, 428356467, 31945411, -334911257, 356629294, -6424828, -976652162, 311109983, -17390473],
                    [2155300609, -469982416, 250456117, 998042945, -933469681, -3031689, 682819030, 7999055701, 0, -369629425, 230717691, -166173161, -157060312, -531259401, -278542930, -428356467, 514686157, -257239687, -1667510943, 1575590156, -110326385, -1209393136, 773135274, 86990334],
                    [5834059, -299020127, -522805349, -182888165, -420945395, -68048013, 165911639, 0, 1174723220, 61852160, -41656553, 118737089, 50314930, 314705526, -442399716, 31945411, 257239687, -508932505, 33952306, 57507434, -66788569, 4952184, -55731723, 294239560],
                    [375554735, 131552880, 15664219, -728345550, -15162414, 41850236, -506133134, -369629425, 61852160, 1650880369, -98838543, 165862339, -762294365, 237146008, 49399800, -58950176, 157060312, 50314930, 180539915, 29094270, 32698653, -144253123, -38475271, -3567240],
                    [2360832151, 956480246, 231328720, 2037101413, -444324413, 185929828, 838788584, 230717691, -41656553, -98838543, 9941071093, 0, -237146008, 259444504, -160171715, -638799315, -531259401, -314705526, -2394881230, 880110822, -297629618, -1869274018, 1568632628, -57968426],
                    [11936973, -165551190, -274992055, -151547337, -387372028, -486989720, 75130361, -166173161, 118737089, 165862339, 0, 1298951838, 49399800, 160171715, 28149331, 59404657, 278542930, -442399716, -18278241, 239417616, -407113231, 26324103, 16263909, 92645154],
                    [-144253123, 38475271, -3567240, 180539915, -29094270, 32698653, -58950176, -157060312, 50314930, -762294365, -237146008, 49399800, 1650880369, 98838543, 165862339, -506133134, 369629425, 61852160, -728345550, 15162414, 41850236, 375554735, -131552880, 15664219],
                    [1869274018, 1568632628, 57968426, 2394881230, 880110822, 297629618, 638799315, -531259401, 314705526, 237146008, 259444504, 160171715, 98838543, 9941071093, 0, -838788584, 230717691, 41656553, -2037101413, -444324413, -185929828, -2360832151, 956480246, -231328720],
                    [26324103, -16263909, 92645154, -18278241, -239417616, -407113231, 59404657, -278542930, -442399716, 49399800, -160171715, 28149331, 165862339, 0, 1298951838, 75130361, 166173161, 118737089, -151547337, 387372028, -486989720, 11936973, 165551190, -274992055],
                    [-976652162, -311109983, -17390473, -334911257, -356629294, -6424828, 243236302, -428356467, 31945411, -58950176, -638799315, 59404657, -506133134, -838788584, 75130361, 1424865350, -682819030, 165911639, 258981975, 440917409, 108364160, -39563611, -60124270, 84610574],
                    [1209393136, 773135274, -86990334, 1667510943, 1575590156, 110326385, 428356467, 514686157, 257239687, 157060312, -531259401, 278542930, 369629425, 230717691, 166173161, -682819030, 7999055701, 0, -998042945, -933469681, 3031689, -2155300609, -469982416, -250456117],
                    [4952184, 55731723, 294239560, 33952306, -57507434, -66788569, 31945411, -257239687, -508932505, 50314930, -314705526, -442399716, 61852160, 41656553, 118737089, 165911639, 0, 1174723220, -182888165, 420945395, -68048013, 5834059, 299020127, -522805349],
                    [-1997983512, -484380353, 100359405, -1498277014, -984915366, 45750647, -334911257, -1667510943, 33952306, 180539915, -2394881230, -18278241, -728345550, -2037101413, -151547337, 258981975, -998042945, -182888165, 4091685501, -878977271, 165911639, 11888371, -479443943, -245774815],
                    [965020092, 20203813, -188198133, 984915366, 1135168174, -92005689, 356629294, 1575590156, 57507434, 29094270, 880110822, 239417616, 15162414, -444324413, 387372028, 440917409, -933469681, 420945395, -878977271, 6157753995, 0, -1885346984, -1617456562, 159421720],
                    [12319906, 64130619, 205218456, 45750647, 92005689, 243447593, -6424828, -110326385, -66788569, 32698653, -297629618, -407113231, 41850236, -185929828, -486989720, 108364160, 3031689, -68048013, 165911639, 0, 784823460, 27492146, 383037868, -145847834],
                    [-1244722390, -528203792, 70426422, -1997983512, -965020092, 12319906, -976652162, -1209393136, 4952184, -144253123, -1869274018, 26324103, 375554735, -2360832151, 11936973, -39563611, -2155300609, 5834059, 11888371, -1885346984, 27492146, 4023738809, -578732887, 165911391],
                    [528203792, -43752401, -82340823, 484380353, 20203813, -64130619, 311109983, 773135274, -55731723, -38475271, 1568632628, 16263909, -131552880, 956480246, 165551190, -60124270, -469982416, 299020127, -479443943, -1617456562, 383037868, -578732887, 2094723886, 0],
                    [70426422, 82340823, -143125300, 100359405, 188198133, 205218456, -17390473, 86990334, 294239560, -3567240, -57968426, 92645154, 15664219, -231328720, -274992055, 84610574, -250456117, -522805349, -245774815, 159421720, -145847834, 165911391, 0, 537789540],
                ],
            },
        ],
        "lower": 95766580,
        "mesh": 1024,
    },
    "10": {
        "weight": 1000,
        "h": 0,
        "grids": [
            {
                "step": 20,
                "Q": [
                    [2373196304, 250220416, 227066798, -582114981, 426345818, 5612236, -282308230, 309104416, -6620564, -340436742, 251916528, -1870066, -282730758, 214820149, -2462402, -273326066, 150903552, -781324, -305592768, 105414626, 325734, -307025123, 22567760, 2772560],
                    [250220416, 732317487, 0, -115540280, -625929512, -79338573, -19757984, -91587516, -32760246, -31470519, -90848209, -43901262, -35779432, 31856106, -24067969, -17263673, 106373939, -9919877, -11531945, 106352789, 4921352, -22567760, -7737858, 18850580],
                    [227066798, 0, 65820613, 27633435, 18216626, -12426620, -6159399, 30038479, -31503382, -1631495, 55370599, -39382430, 638999, 30115232, -23924152, 1501698, 20733440, -3026119, -4056434, -10418567, 16035238, 2772560, -18850580, 30421241],
                    [-582114981, -115540280, 27633435, 2423206672, 39838494, 165243863, -550852933, 456146860, 26514743, -223402630, 259608155, 3833405, -282654915, 202202219, 9711459, -246268632, 137890734, 5145398, -231200817, 51380490, 1012723, -305592768, 11531945, -4056434],
                    [426345818, -625929512, 18216626, 39838494, 1682128288, 0, -67465080, -696930648, -80546703, -74776623, 39201439, -3925110, -76864114, -146250762, -41190255, -93374382, -26296894, -20849339, -51380490, 100101177, -16243182, -105414626, 106352789, 10418567],
                    [5612236, -79338573, -12426620, 165243863, 0, 64334298, 1959658, 60921262, -8316193, -7052004, -3704943, -14727085, -349319, 25721390, -26437722, 39269, 16707156, -16600606, 1012723, 16243182, -1219007, 325734, -4921352, 16035238],
                    [-282308230, -19757984, -6159399, -550852933, -67465080, 1959658, 2371018152, -42654655, 165244004, -531579440, 317771896, 12222860, -222881182, 175227316, -5540161, -263925641, 128143908, 1732779, -246268632, 93374382, 39269, -273326066, 17263673, 1501698],
                    [309104416, -91587516, 30038479, 456146860, -696930648, 60921262, -42654655, 1905383146, 0, -171346977, -568631052, -53496662, -134635577, 137625919, 22849330, -128143908, -135519424, -28370020, -137890734, -26296894, -16707156, -150903552, 106373939, -20733440],
                    [-6620564, -32760246, -31503382, 26514743, -80546703, -8316193, 165244004, 0, 76432526, 8913761, 59529205, 4287246, -4355234, -25037891, -2025551, 1732779, 28370020, -20009288, 5145398, 20849339, -16600606, -781324, 9919877, -3026119],
                    [-340436742, -31470519, -1631495, -223402630, -74776623, -7052004, -531579440, -171346977, 8913761, 2362132273, -12073142, 165244135, -478683070, 223930126, 7625242, -222881182, 134635577, -4355234, -282654915, 76864114, -349319, -282730758, 35779432, 638999],
                    [251916528, -90848209, 55370599, 259608155, 39201439, -3704943, 317771896, -568631052, 59529205, -12073142, 1726062640, 0, -223930126, -420093236, -34581696, -175227316, 137625919, 25037891, -202202219, -146250762, -25721390, -214820149, 31856106, -30115232],
                    [-1870066, -43901262, -39382430, 3833405, -3925110, -14727085, 12222860, -53496662, 4287246, 165244135, 0, 83394984, 7625242, 34581696, 16971024, -5540161, -22849330, -2025551, 9711459, 41190255, -26437722, -2462402, 24067969, -23924152],
                    [-282730758, -35779432, 638999, -282654915, -76864114, -349319, -222881182, -134635577, -4355234, -478683070, -223930126, 7625242, 2362132273, 12073142, 165244135, -531579440, 171346977, 8913761, -223402630, 74776623, -7052004, -340436742, 31470519, -1631495],
                    [214820149, 31856106, 30115232, 202202219, -146250762, 25721390, 175227316, 137625919, -25037891, 223930126, -420093236, 34581696, 12073142, 1726062640, 0, -317771896, -568631052, -59529205, -259608155, 39201439, 3704943, -251916528, -90848209, -55370599],
                    [-2462402, -24067969, -23924152, 9711459, -41190255, -26437722, -5540161, 22849330, -2025551, 7625242, -34581696, 16971024, 165244135, 0, 83394984, 12222860, 53496662, 4287246, 3833405, 3925110, -14727085, -1870066, 43901262, -39382430],
                    [-273326066, -17263673, 1501698, -246268632, -93374382, 39269, -263925641, -128143908, 1732779, -222881182, -175227316, -5540161, -531579440, -317771896, 12222860, 2371018152, 42654655, 165244004, -550852933, 67465080, 1959658, -282308230, 19757984, -6159399],
                    [150903552, 106373939, 20733440, 137890734, -26296894, 16707156, 128143908, -135519424, 28370020, 134635577, 137625919, -22849330, 171346977, -568631052, 53496662, 42654655, 1905383146, 0, -456146860, -696930648, -60921262, -309104416, -91587516, -30038479],
                    [-781324, -9919877, -3026119, 5145398, -20849339, -16600606, 1732779, -28370020, -20009288, -4355234, 25037891, -2025551, 8913761, -59529205, 4287246, 165244004, 0, 76432526, 26514743, 80546703, -8316193, -6620564, 32760246, -31503382],
                    [-305592768, -11531945, -4056434, -231200817, -51380490, 1012723, -246268632, -137890734, 5145398, -282654915, -202202219, 9711459, -223402630, -259608155, 3833405, -550852933, -456146860, 26514743, 2423206672, -39838494, 165243863, -582114981, 115540280, 27633435],
                    [105414626, 106352789, -10418567, 51380490, 100101177, 16243182, 93374382, -26296894, 20849339, 76864114, -146250762, 41190255, 74776623, 39201439, 3925110, 67465080, -696930648, 80546703, -39838494, 1682128288, 0, -426345818, -625929512, -18216626],
                    [325734, 4921352, 16035238, 1012723, -16243182, -1219007, 39269, -16707156, -16600606, -349319, -25721390, -26437722, -7052004, 3704943, -14727085, 1959658, -60921262, -8316193, 165243863, 0, 64334298, 5612236, 79338573, -12426620],
                    [-307025123, -22567760, 2772560, -305592768, -105414626, 325734, -273326066, -150903552, -781324, -282730758, -214820149, -2462402, -340436742, -251916528, -1870066, -282308230, -309104416, -6620564, -582114981, -426345818, 5612236, 2373196304, -250220416, 165243484],
                    [22567760, -7737858, -18850580, 11531945, 106352789, -4921352, 17263673, 106373939, 9919877, 35779432, 31856106, 24067969, 31470519, -90848209, 43901262, 19757984, -91587516, 32760246, 115540280, -625929512, 79338573, -250220416, 732317487, 0],
                    [2772560, 18850580, 30421241, -4056434, 10418567, 16035238, 1501698, -20733440, -3026119, 638999, -30115232, -23924152, -1631495, -55370599, -39382430, -6159399, -30038479, -31503382, 27633435, -18216626, -12426620, 165243484, 0, 65820613],
                ],
            },
            {
                "step": 46,
                "Q": [
                    [4296073973, 400273045, 171029793, -549981229, 1958369034, 66771163, -292016879, 2266099469, 44694661, 581949728, 2278641898, 43687701, -80114511, 1496412795, 19196570, -923733976, 919508513, -7041037, -1796115586, 949313631, 8097138, -1223965993, 617016409, 62210505],
                    [400273045, 2225432038, 0, 743915533, -1827121576, -380054082, -71534680, -633776571, -303021227, 100859397, 1042216364, -165270370, 140100212, 1715619252, -17622774, -238695857, 762795595, 46014082, -490475602, -6278714, 62210923, -617016409, -3657617, 87826854],
                    [171029793, 0, 525660745, -292751153, -126922181, -147996760, 41796461, 231524755, -514128141, 19145813, 227617130, -258159477, 4827126, 59992146, 92415819, -6018590, -82940525, 278121169, 101120769, -167577993, 189930901, 62210505, -87826854, -126950779],
                    [-549981229, 743915533, -292751153, 4990306538, 370518657, 171029402, -369923854, 703744304, -201814315, -1066704804, 2082610890, -160977917, 596984887, 2534841209, -3961415, -256581888, 1475867285, 34537746, -1565538008, 749061316, 46101854, -1796115586, 490475602, 101120769],
                    [1958369034, -1827121576, -126922181, 370518657, 6339991476, 0, -302811739, -903796485, -372199109, 5941847, -838493401, -356832730, -57565103, 625674330, -235889750, -297600509, 1546274946, -57507289, -749061316, 1123085907, 80961066, -949313631, -6278714, 167577993],
                    [66771163, -380054082, -147996760, 171029402, 0, 754365687, 50883289, -26131913, -46426427, 32491644, 175844863, -491281473, 47865773, 290859686, -385805293, 8242895, 100641272, -53694063, 46101854, -80961066, 231059385, 8097138, -62210923, 189930901],
                    [-292016879, -71534680, 41796461, -369923854, -302811739, 50883289, 2675443698, 367017125, 171029402, -1242993714, 450147643, 23072425, -128664310, 601162817, 35980803, 544497298, 505912276, 38724385, -256581888, 297600509, 8242895, -923733976, 238695857, -6018590],
                    [2266099469, -633776571, 231524755, 703744304, -903796485, -26131913, 367017125, 8244036133, 0, -268581055, 151497598, -176597915, -162977691, -1182051069, -291334675, -505912276, 189551327, -262131565, -1475867285, 1546274946, -100641272, -919508513, 762795595, 82940525],
                    [44694661, -303021227, -514128141, -201814315, -372199109, -46426427, 171029402, 0, 1139845578, 48859233, -48324714, 119240123, 52715166, 312350670, -461753664, 38724385, 262131565, -479702425, 34537746, 57507289, -53694063, -7041037, -46014082, 278121169],
                    [581949728, 100859397, 19145813, -1066704804, 5941847, 32491644, -1242993714, -268581055, 48859233, 3287534959, -257962481, 171028873, -1940777902, -78252675, 20851327, -128664310, 162977691, 52715166, 596984887, 57565103, 47865773, -80114511, -140100212, 4827126],
                    [2278641898, 1042216364, 227617130, 2082610890, -838493401, 175844863, 450147643, 151497598, -48324714, -257962481, 10220090906, 0, 78252675, 209033766, -161581776, -601162817, -1182051069, -312350670, -2534841209, 625674330, -290859686, -1496412795, 1715619252, -59992146],
                    [43687701, -165270370, -258159477, -160977917, -356832730, -491281473, 23072425, -176597915, 119240123, 171028873, 0, 1281576178, 20851327, 161581776, 39306801, 35980803, 291334675, -461753664, -3961415, 235889750, -385805293, 19196570, 17622774, 92415819],
                    [-80114511, 140100212, 4827126, 596984887, -57565103, 47865773, -128664310, -162977691, 52715166, -1940777902, 78252675, 20851327, 3287534959, 257962481, 171028873, -1242993714, 268581055, 48859233, -1066704804, -5941847, 32491644, 581949728, -100859397, 19145813],
                    [1496412795, 1715619252, 59992146, 2534841209, 625674330, 290859686, 601162817, -1182051069, 312350670, -78252675, 209033766, 161581776, 257962481, 10220090906, 0, -450147643, 151497598, 48324714, -2082610890, -838493401, -175844863, -2278641898, 1042216364, -227617130],
                    [19196570, -17622774, 92415819, -3961415, -235889750, -385805293, 35980803, -291334675, -461753664, 20851327, -161581776, 39306801, 171028873, 0, 1281576178, 23072425, 176597915, 119240123, -160977917, 356832730, -491281473, 43687701, 165270370, -258159477],
                    [-923733976, -238695857, -6018590, -256581888, -297600509, 8242895, 544497298, -505912276, 38724385, -128664310, -601162817, 35980803, -1242993714, -450147643, 23072425, 2675443698, -367017125, 171029402, -369923854, 302811739, 50883289, -292016879, 71534680, 41796461],
                    [919508513, 762795595, -82940525, 1475867285, 1546274946, 100641272, 505912276, 189551327, 262131565, 162977691, -1182051069, 291334675, 268581055, 151497598, 176597915, -367017125, 8244036133, 0, -703744304, -903796485, 26131913, -2266099469, -633776571, -231524755],
                    [-7041037, 46014082, 278121169, 34537746, -57507289, -53694063, 38724385, -262131565, -479702425, 52715166, -312350670, -461753664, 48859233, 48324714, 119240123, 171029402, 0, 1139845578, -201814315, 372199109, -46426427, 44694661, 303021227, -514128141],
                    [-1796115586, -490475602, 101120769, -1565538008, -749061316, 46101854, -256581888, -1475867285, 34537746, 596984887, -2534841209, -3961415, -1066704804, -2082610890, -160977917, -369923854, -703744304, -201814315, 4990306538, -370518657, 171029402, -549981229, -743915533, -292751153],
                    [949313631, -6278714, -167577993, 749061316, 1123085907, -80961066, 297600509, 1546274946, 57507289, 57565103, 625674330, 235889750, -5941847, -838493401, 356832730, 302811739, -903796485, 372199109, -370518657, 6339991476, 0, -1958369034, -1827121576, 126922181],
                    [8097138, 62210923, 189930901, 46101854, 80961066, 231059385, 8242895, -100641272, -53694063, 47865773, -290859686, -385805293, 32491644, -175844863, -491281473, 50883289, 26131913, -46426427, 171029402, 0, 754365687, 66771163, 380054082, -147996760],
                    [-1223965993, -617016409, 62210505, -1796115586, -949313631, 8097138, -923733976, -919508513, -7041037, -80114511, -1496412795, 19196570, 581949728, -2278641898, 43687701, -292016879, -2266099469, 44694661, -549981229, -1958369034, 66771163, 4296073973, -400273045, 171029793],
                    [617016409, -3657617, -87826854, 490475602, -6278714, -62210923, 238695857, 762795595, -46014082, -140100212, 1715619252, 17622774, -100859397, 1042216364, 165270370, 71534680, -633776571, 303021227, -743915533, -1827121576, 380054082, -400273045, 2225432038, 0],
                    [62210505, 87826854, -126950779, 101120769, 167577993, 189930901, -6018590, 82940525, 278121169, 4827126, -59992146, 92415819, 19145813, -227617130, -258159477, 41796461, -231524755, -514128141, -292751153, 126922181, -147996760, 171029793, 0, 525660745],
                ],
            },
        ],
        "lower": 96027821,
        "mesh": 1024,
    },
    "11": {
        "weight": 1000,
        "h": 0,
        "mesh": 1024,
        "grids": [
            {
                "step": 20,
                "Q": [
                    [2998755362, 298720879, 189429556, -533392078, 563975744, 4438179, -373019061, 430230355, -5167389, -450366170, 369545658, -1199529, -363538261, 305130039, -1548720, -362775167, 226674998, 136228, -458507494, 146671164, 635550, -457339118, 30370773, 1670839],
                    [298720879, 998302300, 0, -125655230, -873106370, -104384686, -8861350, -142086579, -44781322, -45436268, -104279108, -52461984, -46305919, 54707656, -25873119, -28663391, 141716823, -11707679, -17648647, 160054200, 5966975, -30370773, -25819938, 23512154],
                    [189429556, 0, 80072153, 38499549, 9395950, -13417350, -16274469, 47099677, -41429803, -4995864, 74215063, -46473448, 22487, 40840632, -31673376, 4440433, 29912287, -4854867, -7853503, -16334874, 20886692, 1670839, -23512154, 39237033],
                    [-533392078, -125655230, 38499549, 3025002345, -15887991, 189429601, -597140950, 719105872, 37026286, -316062957, 390806565, 11870276, -392088635, 324912215, 17038399, -333038565, 196408315, 7614598, -393010777, 69297143, 2186185, -458507494, 17648647, -7853503],
                    [563975744, -873106370, 9395950, -15887991, 2416206504, 0, 13341827, -1038012007, -113584056, -103215681, 18835771, -16335599, -114926611, -238902260, -58539468, -131690966, -18956749, -27838963, -69297143, 153878383, -19955225, -146671164, 160054200, 16334874],
                    [4438179, -104384686, -13417350, 189429601, 0, 83173867, -10549598, 87263911, -14106787, -6903393, 5049893, -24410042, -991071, 30319377, -29926921, -344040, 19922865, -22629740, 2186185, 19955225, 1222895, 635550, -5966975, 20886692],
                    [-373019061, -8861350, -16274469, -597140950, 13341827, -10549598, 2933263841, -184657110, 189428518, -566197475, 435120491, 7285223, -323240752, 221250392, -10386397, -378479247, 197112124, 1172699, -333038565, 131690966, -344040, -362775167, 28663391, 4440433],
                    [430230355, -142086579, 47099677, 719105872, -1038012007, 87263911, -184657110, 2768324602, 0, -177739097, -784111439, -64961409, -166695187, 194158551, 27912584, -197112124, -216296779, -37235741, -196408315, -18956749, -19922865, -226674998, 141716823, -29912287],
                    [-5167389, -44781322, -41429803, 37026286, -113584056, -14106787, 189428518, 0, 100543497, -255075, 78721033, 6101473, -6416588, -32260954, -4789510, 1172699, 37235741, -19795505, 7614598, 27838963, -22629740, 136228, 11707679, -4854867],
                    [-450366170, -45436268, -4995864, -316062957, -103215681, -6903393, -566197475, -177739097, -255075, 2901612277, -49605745, 189429256, -490602656, 292940736, 3778442, -323240752, 166695187, -6416588, -392088635, 114926611, -991071, -363538261, 46305919, 22487],
                    [369545658, -104279108, 74215063, 390806565, 18835771, 5049893, 435120491, -784111439, 78721033, -49605745, 2384155839, 0, -292940736, -496519268, -38479937, -221250392, 194158551, 32260954, -324912215, -238902260, -30319377, -305130039, 54707656, -40840632],
                    [-1199529, -52461984, -46473448, 11870276, -16335599, -24410042, 7285223, -64961409, 6101473, 189429256, 0, 104100132, 3778442, 38479937, 24949805, -10386397, -27912584, -4789510, 17038399, 58539468, -29926921, -1548720, 25873119, -31673376],
                    [-363538261, -46305919, 22487, -392088635, -114926611, -991071, -323240752, -166695187, -6416588, -490602656, -292940736, 3778442, 2901612277, 49605745, 189429256, -566197475, 177739097, -255075, -316062957, 103215681, -6903393, -450366170, 45436268, -4995864],
                    [305130039, 54707656, 40840632, 324912215, -238902260, 30319377, 221250392, 194158551, -32260954, 292940736, -496519268, 38479937, 49605745, 2384155839, 0, -435120491, -784111439, -78721033, -390806565, 18835771, -5049893, -369545658, -104279108, -74215063],
                    [-1548720, -25873119, -31673376, 17038399, -58539468, -29926921, -10386397, 27912584, -4789510, 3778442, -38479937, 24949805, 189429256, 0, 104100132, 7285223, 64961409, 6101473, 11870276, 16335599, -24410042, -1199529, 52461984, -46473448],
                    [-362775167, -28663391, 4440433, -333038565, -131690966, -344040, -378479247, -197112124, 1172699, -323240752, -221250392, -10386397, -566197475, -435120491, 7285223, 2933263841, 184657110, 189428518, -597140950, -13341827, -10549598, -373019061, 8861350, -16274469],
                    [226674998, 141716823, 29912287, 196408315, -18956749, 19922865, 197112124, -216296779, 37235741, 166695187, 194158551, -27912584, 177739097, -784111439, 64961409, 184657110, 2768324602, 0, -719105872, -1038012007, -87263911, -430230355, -142086579, -47099677],
                    [136228, -11707679, -4854867, 7614598, -27838963, -22629740, 1172699, -37235741, -19795505, -6416588, 32260954, -4789510, -255075, -78721033, 6101473, 189428518, 0, 100543497, 37026286, 113584056, -14106787, -5167389, 44781322, -41429803],
                    [-458507494, -17648647, -7853503, -393010777, -69297143, 2186185, -333038565, -196408315, 7614598, -392088635, -324912215, 17038399, -316062957, -390806565, 11870276, -597140950, -719105872, 37026286, 3025002345, 15887991, 189429601, -533392078, 125655230, 38499549],
                    [146671164, 160054200, -16334874, 69297143, 153878383, 19955225, 131690966, -18956749, 27838963, 114926611, -238902260, 58539468, 103215681, 18835771, 16335599, -13341827, -1038012007, 113584056, 15887991, 2416206504, 0, -563975744, -873106370, -9395950],
                    [635550, 5966975, 20886692, 2186185, -19955225, 1222895, -344040, -19922865, -22629740, -991071, -30319377, -29926921, -6903393, -5049893, -24410042, -10549598, -87263911, -14106787, 189429601, 0, 83173867, 4438179, 104384686, -13417350],
                    [-457339118, -30370773, 1670839, -458507494, -146671164, 635550, -362775167, -226674998, 136228, -363538261, -305130039, -1548720, -450366170, -369545658, -1199529, -373019061, -430230355, -5167389, -533392078, -563975744, 4438179, 2998755362, -298720879, 189429556],
                    [30370773, -25819938, -23512154, 17648647, 160054200, -5966975, 28663391, 141716823, 11707679, 46305919, 54707656, 25873119, 45436268, -104279108, 52461984, 8861350, -142086579, 44781322, 125655230, -873106370, 104384686, -298720879, 998302300, 0],
                    [1670839, 23512154, 39237033, -7853503, 16334874, 20886692, 4440433, -29912287, -4854867, 22487, -40840632, -31673376, -4995864, -74215063, -46473448, -16274469, -47099677, -41429803, 38499549, -9395950, -13417350, 189429556, 0, 80072153],
                ],
            },
            {
                "step": 46,
                "Q": [
                    [5302818833, -135602467, 189429256, -2387392120, 2510933872, 196485384, -377286025, 2654934877, 162917450, 1271395446, 2006982172, 115601141, -325279013, 638348906, 17730434, -916932344, 521015559, -21726241, -1754272185, 958053347, -7960511, -790627148, 604139363, 25395408],
                    [-135602467, 2075340517, 0, 1224988224, -2004830170, -346649559, -212758856, -718974629, -267682604, 78792996, 1064849281, -139786306, 318031380, 1698806244, -14003775, -180857588, 658958759, 27369515, -514927730, -36642000, 49137524, -604139363, 36107803, 81450362],
                    [189429256, 0, 517856961, -459379214, -84763805, -150308016, -11039675, 217463631, -500516800, 30239913, 217336932, -250553985, 13429353, 59621526, 83718410, 7465529, -69921386, 261266262, 125841962, -145294321, 191206016, 25395408, -81450362, -116678184],
                    [-2387392120, 1224988224, -459379214, 8106478958, -634709544, 189429320, -1268003720, 214570141, -291157089, -1942993643, 2563486698, -204370361, 1904532018, 3413026807, 9690240, -402340700, 1622498751, 31540596, -2280909119, 620585747, 54844148, -1754272185, 514927730, 125841962],
                    [2510933872, -2004830170, -84763805, -634709544, 6729405088, 0, -30702570, -822184682, -338004614, 153208383, -1197804222, -324955358, -138830613, 442646653, -220256545, -296993353, 1604997390, -52695400, -620585747, 1166323109, 68709705, -958053347, -36642000, 145294321],
                    [196485384, -346649559, -150308016, 189429320, 0, 740149920, -21723453, -24587593, -52184621, 23356825, 160291619, -476811269, 80536113, 273399558, -364786265, 15382474, 92398476, -53425088, 54844148, -68709705, 210290284, -7960511, -49137524, 191206016],
                    [-377286025, -212758856, -11039675, -1268003720, -30702570, -21723453, 4379862408, 178046127, 189429320, -2997405615, -288654135, -49555386, 545356281, 567653834, 13823230, 1037258882, 675872646, 37879344, -402340700, 296993353, 15382474, -916932344, 180857588, 7465529],
                    [2654934877, -718974629, 217463631, 214570141, -822184682, -24587593, 178046127, 8597323170, 0, 52277993, 192273494, -180271387, -276523300, -1732693702, -312295774, -675872646, 73313107, -253451590, -1622498751, 1604997390, -92398476, -521015559, 658958759, 69921386],
                    [162917450, -267682604, -500516800, -291157089, -338004614, -52184621, 189429320, 0, 1120837201, 31199667, -50591224, 119818861, 83744809, 320634526, -457540107, 37879344, 253451590, -455798231, 31540596, 52695400, -53425088, -21726241, -27369515, 261266262],
                    [1271395446, 78792996, 30239913, -1942993643, 153208383, 23356825, -2997405615, 52277993, 31199667, 7844272287, -547402943, 189429483, -6291652172, -884209492, -26272861, 545356281, 276523300, 83744809, 1904532018, 138830613, 80536113, -325279013, -318031380, 13429353],
                    [2006982172, 1064849281, 217336932, 2563486698, -1197804222, 160291619, -288654135, 192273494, -50591224, -547402943, 10365940195, 0, 884209492, 77622106, -166219958, -567653834, -1732693702, -320634526, -3413026807, 442646653, -273399558, -638348906, 1698806244, -59621526],
                    [115601141, -139786306, -250553985, -204370361, -324955358, -476811269, -49555386, -180271387, 119818861, 189429483, 0, 1251165581, -26272861, 166219958, 37478994, 13823230, 312295774, -457540107, 9690240, 220256545, -364786265, 17730434, 14003775, 83718410],
                    [-325279013, 318031380, 13429353, 1904532018, -138830613, 80536113, 545356281, -276523300, 83744809, -6291652172, 884209492, -26272861, 7844272287, 547402943, 189429483, -2997405615, -52277993, 31199667, -1942993643, -153208383, 23356825, 1271395446, -78792996, 30239913],
                    [638348906, 1698806244, 59621526, 3413026807, 442646653, 273399558, 567653834, -1732693702, 320634526, -884209492, 77622106, 166219958, 547402943, 10365940195, 0, 288654135, 192273494, 50591224, -2563486698, -1197804222, -160291619, -2006982172, 1064849281, -217336932],
                    [17730434, -14003775, 83718410, 9690240, -220256545, -364786265, 13823230, -312295774, -457540107, -26272861, -166219958, 37478994, 189429483, 0, 1251165581, -49555386, 180271387, 119818861, -204370361, 324955358, -476811269, 115601141, 139786306, -250553985],
                    [-916932344, -180857588, 7465529, -402340700, -296993353, 15382474, 1037258882, -675872646, 37879344, 545356281, -567653834, 13823230, -2997405615, 288654135, -49555386, 4379862408, -178046127, 189429320, -1268003720, 30702570, -21723453, -377286025, 212758856, -11039675],
                    [521015559, 658958759, -69921386, 1622498751, 1604997390, 92398476, 675872646, 73313107, 253451590, 276523300, -1732693702, 312295774, -52277993, 192273494, 180271387, -178046127, 8597323170, 0, -214570141, -822184682, 24587593, -2654934877, -718974629, -217463631],
                    [-21726241, 27369515, 261266262, 31540596, -52695400, -53425088, 37879344, -253451590, -455798231, 83744809, -320634526, -457540107, 31199667, 50591224, 119818861, 189429320, 0, 1120837201, -291157089, 338004614, -52184621, 162917450, 267682604, -500516800],
                    [-1754272185, -514927730, 125841962, -2280909119, -620585747, 54844148, -402340700, -1622498751, 31540596, 1904532018, -3413026807, 9690240, -1942993643, -2563486698, -204370361, -1268003720, -214570141, -291157089, 8106478958, 634709544, 189429320, -2387392120, -1224988224, -459379214],
                    [958053347, -36642000, -145294321, 620585747, 1166323109, -68709705, 296993353, 1604997390, 52695400, 138830613, 442646653, 220256545, -153208383, -1197804222, 324955358, 30702570, -822184682, 338004614, 634709544, 6729405088, 0, -2510933872, -2004830170, 84763805],
                    [-7960511, 49137524, 191206016, 54844148, 68709705, 210290284, 15382474, -92398476, -53425088, 80536113, -273399558, -364786265, 23356825, -160291619, -476811269, -21723453, 24587593, -52184621, 189429320, 0, 740149920, 196485384, 346649559, -150308016],
                    [-790627148, -604139363, 25395408, -1754272185, -958053347, -7960511, -916932344, -521015559, -21726241, -325279013, -638348906, 17730434, 1271395446, -2006982172, 115601141, -377286025, -2654934877, 162917450, -2387392120, -2510933872, 196485384, 5302818833, 135602467, 189429256],
                    [604139363, 36107803, -81450362, 514927730, -36642000, -49137524, 180857588, 658958759, -27369515, -318031380, 1698806244, 14003775, -78792996, 1064849281, 139786306, 212758856, -718974629, 267682604, -1224988224, -2004830170, 346649559, 135602467, 2075340517, 0],
                    [25395408, 81450362, -116678184, 125841962, 145294321, 191206016, 7465529, 69921386, 261266262, 13429353, -59621526, 83718410, 30239913, -217336932, -250553985, -11039675, -217463631, -500516800, -459379214, 84763805, -150308016, 189429256, 0, 517856961],
                ],
            },
        ],
        "lower": 96262976,
        "scalar": 999141,
    },
}


assert set(map(int, DATA)) == set(range(2, 12))


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--quick"]):
        raise SystemExit("Usage: python -B verify_constants.py [--quick]")
    verify("--quick" in sys.argv)
