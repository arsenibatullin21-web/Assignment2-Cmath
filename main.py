"""Assignment 2: six handwritten linear-system solvers. Run: python assignment2_linear_systems.py A"""
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SETS = {
 'A': (
     [[10,-1,2],
      [-1,11,-1],
      [2,-1,10]],
    [6,22,-10],
      1.6,
     [[2,4,16,-5],
      [15,-2,3,4],
      [-3,2,6,20],
      [3,-18,5,-4]],
     [30,23,7,31],
     0,
     [[0,1,1],
      [1,2,1],
      [1,1,3]],
     [2,4,5],
     14
 ),
 'B': (
     [[8,2,-1],
      [1,9,3],
      [-2,1,7]],
     [13,-4,2],
     1.5,
     [[4,2,-3,16],
      [3,-5,19,2],
      [14,3,-4,2],
      [-2,17,4,5]],
     [27,-11,34,-3],
     1,
     [[0,2,1],
      [1,1,1],
      [2,1,3]],
     [3,3,6],
     15),
 'C': (
     [[12,3,-2],
      [2,10,1],
      [-1,4,9]],
     [-13,10,23],
     0.8,
     [[2,-15,4,3],
      [3,-2,5,14],
      [18,4,-3,5],
      [-4,3,17,2]],
     [-17,-25,-9,16],
     2,
     [[0,1,-1],
      [2,1,1],
      [1,3,1]],
     [0,4,5],
     16
 ),
 'D': (
     [[9,-2,3],
      [2,8,-1],
      [1,-3,11]],
     [32,-3,17],
     1.6,
     [[3,-4,15,-2],
      [-5,2,4,17],
      [4,19,-2,6],
      [16,-3,5,2]],
     [-13,26,40,-20],
     3,
     [[0,-1,2],
      [1,2,1],
      [3,1,2]],
     [1,4,6],
     15
 ),
 'E': (
     [[7,1,-2],
      [-1,6,2],
      [3,-1,10]],
    [1,-9,25],
     0.7,
     [[4,-3,2,15],
      [17,2,-6,3],
      [3,14,4,-2],
      [-2,5,18,6]],
     [29,31,9,-3],
     4,
     [[0,3,1],
      [1,1,2],
      [2,1,1]],
     [4,4,4],
     14
 ),
 'F': (
     [[11,-3,2],
      [1,9,-4],
      [2,1,8]],
     [-23,3,5],
     1.5,
     [[5,20,-3,4],
      [2,3,-16,5],
      [-3,4,2,18],
      [13,-4,2,3]],
     [-33,-18,-12,36],
     5,
     [[0,1,2],
      [2,1,1],
      [1,2,3]],
     [3,4,6],
     13
 )
}

def determinant(a):
    """Cofactor expansion: no library determinant."""
    n = len(a)
    if n == 1:
        return a[0][0]
    return sum((-1)**j * a[0][j] * determinant([row[:j]+row[j+1:] for row in a[1:]]) for j in range(n))

def cramer(A, b):
    a = A.tolist(); d = determinant(a)
    if d == 0:
        return None, 0, 'singular'
    x = []
    for j in range(len(b)):
        M = [row[:] for row in a]
        for i in range(len(b)):
            M[i][j] = b[i]
        x.append(determinant(M)/d)
    return np.array(x), 0, 'solved'

def elimination(A, b, jordan=False, pivot=True):
    M = np.column_stack((A,b)).astype(float); n=len(b); swaps=0
    for k in range(n):
        p = k + int(np.argmax(np.abs(M[k:,k]))) if pivot else k #p = pivot index in a column
        if M[p,k] == 0:
            return None, swaps, 'singular' if pivot else 'failed'
        if p != k:
            M[[k,p]] = M[[p,k]]; swaps += 1
        if jordan:
            M[k] /= M[k,k]
            for i in range(n): #i = row
                if i != k: M[i] -= M[i,k]*M[k]
        else:
            for i in range(k+1,n):
                M[i] -= (M[i,k]/M[k,k])*M[k]
    if jordan: return M[:,-1], swaps, 'solved'
    x=np.zeros(n)
    for i in range(n-1,-1,-1):
        x[i]=(M[i,-1]-np.dot(M[i,i+1:n],x[i+1:n]))/M[i,i]
    return x, swaps, 'solved'

def iterate(A, b, method, omega=1.2, tol=1e-9, max_iter=1000, reference=None):
    n=len(b); x=np.zeros(n); history=[]

    if np.any(np.diag(A)==0):
        return x,0,'failed',history

    for k in range(1,max_iter+1):
        old=x.copy()
        with np.errstate(over='ignore', invalid='ignore'):
            for i in range(n):
                values=old if method=='Jacobi' else x
                total=sum(A[i,j]*values[j] for j in range(n) if j!=i)
                candidate=(b[i]-total)/A[i,i]
                x[i]=(1-omega)*old[i]+omega*candidate if method=='SOR' else candidate

            step=np.linalg.norm(x-old,np.inf)
            residual=np.linalg.norm(b-A@x,np.inf)
            error=np.linalg.norm(x-reference,np.inf) if reference is not None else None
        history.append((k,step,residual,error))

        if not np.all(np.isfinite(x)) or np.linalg.norm(x,np.inf)>1e12:
            return x,k,'diverged',history
        if step<tol:
            return x,k,'converged',history

    return x,max_iter,'max_iter',history


def main():
    letter=(sys.argv[1] if len(sys.argv)>1 else 'A').upper()
    if letter not in SETS: raise SystemExit('Choose set A, B, C, D, E or F.')
    a1,b1,w,a2,b2,m,a4,b4,p=SETS[letter]
    A3=np.array([[1/(i+j+m-1) for j in range(1,5)] for i in range(1,5)])
    ref3=np.ones(4); A4=np.array(a4,float); A4[0,0]=10.0**(-p)
    problems={'P1':(np.array(a1,float),np.array(b1,float),None), 'P2':(np.array(a2,float),np.array(b2,float),None), 'P3':(A3,A3@ref3,ref3), 'P4':(A4,np.array(b4,float),np.linalg.solve(A4,b4))}
    out=Path('assignment2_output_'+letter); out.mkdir(exist_ok=True); rows=[]; histories={}
    def save(problem,name,A,b,ref,result,iterative):
        x,count,status,*tail=result; hist=tail[0] if tail else []
        step=hist[-1][1] if hist else None
        residual=np.linalg.norm(b-A@x,np.inf) if x is not None else None
        error=np.linalg.norm(x-ref,np.inf) if x is not None and ref is not None else None
        fmt=lambda v: '-' if v is None or not np.isfinite(v) else f'{v:.12g}'
        rows.append({'set':letter,'problem':problem,'method':name,'solution':'-' if x is None else '['+', '.join(fmt(t) for t in x)+']','count':count,'count_type':'iterations' if iterative else 'row_swaps','final_step':fmt(step),'residual_inf':fmt(residual),'error_inf':fmt(error),'status':status})
        if hist: histories[(problem,name)]=hist
    for problem,(A,b,ref) in problems.items():
        save(problem,'Cramer',A,b,ref,cramer(A,b),False)
        save(problem,'Gaussian pivoting',A,b,ref,elimination(A,b),False)
        save(problem,'Gauss-Jordan',A,b,ref,elimination(A,b,jordan=True),False)
        for name in ('Jacobi','Gauss-Seidel','SOR'):
            save(problem,name,A,b,ref,iterate(A,b,name,reference=ref),True)
        if problem=='P1': save(problem,f'SOR extra omega={w}',A,b,ref,iterate(A,b,'SOR',omega=w,reference=ref),True)
        if problem=='P4': save(problem,'Gaussian no pivoting',A,b,ref,elimination(A,b,pivot=False),False)
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    def plot(problem,names,metrics,title,filename):
        plt.figure(figsize=(8,5))
        for name,metric in zip(names,metrics):
            h=histories.get((problem,name),[]); points=[(r[0],r[metric]) for r in h if r[metric] is not None and np.isfinite(r[metric]) and r[metric]>0]
            if points:
                xx,yy=zip(*points); plt.semilogy(xx,yy,label=name+(' residual' if metric==2 else ' error' if metric==3 else ''))
        plt.xlabel('Iteration'); plt.ylabel('Infinity norm (log scale)'); plt.title(title); plt.grid(True,which='both'); plt.legend(); plt.tight_layout(); plt.savefig(out/filename,dpi=180); plt.close()
    for problem in ('P1','P2','P3'):
        names=['Jacobi','Gauss-Seidel','SOR']+([f'SOR extra omega={w}'] if problem=='P1' else [])
        plot(problem,names,[1]*len(names),problem+' - step size',problem+'_steps.png')
    plot('P3',['Gauss-Seidel','Gauss-Seidel'],[2,3],'P3 - residual and error','P3_residual_error.png')
    print(f'Set {letter}: {len(rows)} runs saved to {out.resolve()}')
    for row in rows: print(row['problem'],row['method'],row['count'],row['status'],row['residual_inf'])

if __name__=='__main__': main()
