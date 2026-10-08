from pyscf import scf,gto,dft,cc
import numpy ,scipy, sys, os.path , re , math 
from scipy import linalg
from pyscf import lo 
from pyscf.lo.ibo import ibo
from pyscf.lo.edmiston import ER 

# This script provides a standalone PySCF implementation of the
# local-hybrid-like self-interaction correction in Janesko, "Restoring the
# uniform density limit in Perdew-Zunger self-interaction correction". This
# script illustrates the exchange-only LHSIC for a  single neon atom, computed
# post-Hartrtee-Fock. 
#
# Expected outputs are as follows: 
#SCF Done: E =  -128.546849 Hartree HF 
#SCF Done: E =  -128.929561 Hartree DFT MGGA_X_R2SCAN,MGGA_C_R2SCAN 
#SCF Done: E =  -128.893902 Hartree HFDFT MGGA_X_R2SCAN,MGGA_C_R2SCAN 
#SCF Done: E =  -128.869567 Hartree TLMF  0.25 MGGA_X_R2SCAN,MGGA_C_R2SCAN 
#SCF Done: E =  -128.847946 Hartree TLMF  0.50 MGGA_X_R2SCAN,MGGA_C_R2SCAN 
#SCF Done: E =  -128.810823 Hartree TLMF  1.00 MGGA_X_R2SCAN,MGGA_C_R2SCAN 
#SCF Done: E =  -128.754676 Hartree TLMF  2.00 MGGA_X_R2SCAN,MGGA_C_R2SCAN 
#SCF Done: E =  -128.691435 Hartree TLMF  4.00 MGGA_X_R2SCAN,MGGA_C_R2SCAN 
#SCF Done: E =  -128.880931 Hartree SICLMF  0.25 MGGA_X_R2SCAN,MGGA_C_R2SCAN 
#SCF Done: E =  -128.868403 Hartree SICLMF  0.50 MGGA_X_R2SCAN,MGGA_C_R2SCAN 
#SCF Done: E =  -128.844652 Hartree SICLMF  1.00 MGGA_X_R2SCAN,MGGA_C_R2SCAN 
#SCF Done: E =  -128.802161 Hartree SICLMF  2.00 MGGA_X_R2SCAN,MGGA_C_R2SCAN 
#SCF Done: E =  -128.734910 Hartree SICLMF  4.00 MGGA_X_R2SCAN,MGGA_C_R2SCAN 


if __name__=='__main__':

 m=gto.Mole(atom='Ne',basis='def2qzvp')
 m.build()
 ks=scf.UHF(m)
 ks.kernel()
 P=ks.make_rdm1()
 mo_coeff = ks.mo_coeff
 (aorb,borb) = ks.mo_energy 
 Na,Nb=m.nelec
 S = m.intor_symmetric('int1e_ovlp')
 Sm = numpy.linalg.inv(S)
 print('SCF Done: E = %12.6f Hartree HF'%(ks.e_tot))

 # Numerical tests 
 Na2,Nb2=numpy.einsum('sij,ij->s',P,S)
 print('Molecule electrons ',Na,Nb,Na2,Nb2)
 if( (Na-Na2)**2 + (Nb-Nb2)**2 >0.0002):
   sys.exit('Your number of electrons is bad')
 NAO = m.nao
 print('NAO ',NAO)
 NMO = len(aorb)
 nat = m.natm

 # Standard components of the total energy 
 h0=ks.get_hcore()
 Jmat2 = ks.get_j(dm=P)
 Jmat = Jmat2[0] + Jmat2[1] 
 Eother = numpy.einsum('sij,ij->',P,h0) + numpy.einsum('sij,ji->',P,Jmat)/2. +m.get_enuc()
 K=ks.get_k(dm=P)
 EX=-0.5*numpy.einsum('sij,sij->',P,K)

 # Resolution-of-the-identity for exact exchange energy density 
 R=numpy.zeros_like(P)
 R[0]=-0.25*(numpy.dot(Sm,numpy.dot(K[0],P[0])) + numpy.dot(P[0],numpy.dot(K[0],Sm)))
 R[1]=-0.25*(numpy.dot(Sm,numpy.dot(K[1],P[1])) + numpy.dot(P[1],numpy.dot(K[1],Sm)))

 # Generate the auxiliary localized orbitals for SIC
 moas = mo_coeff[0,:,:Na]
 mobs = mo_coeff[1,:,:Nb]
 print('MOAs shape ',moas.shape)
 PPas=[]
 PPbs=[]
 RPas = [] 
 RPbs = [] 
 EXPas = [] 
 EXPbs = [] 
 if(moas.shape[1]<2):
   moasl = moas 
 else:
  mo3 = ibo(m,moas,locmethod='IBO',exponent=4)
  es = ER(m,mo3)
  es.kernel()
  moasl = es.mo_coeff[:,:Na] # AO,MO
 if(mobs.shape[1]<2):
   mobsl = mobs 
 else:
  mo3 = ibo(m,mobs,locmethod='IBO',exponent=4)
  es = ER(m,mo3)
  es.kernel()
  mobsl = es.mo_coeff[:,:Nb] # AO,MO
 print('Projection tests ')
 for imo in range(Na):
  PP = numpy.zeros_like(P)
  PP[0] = numpy.outer(moasl[:,imo],moasl[:,imo])
  PPas.append(PP)
  KP=ks.get_k(dm=PP)
  EXP=-0.5*numpy.einsum('sij,sij->',PP,KP)
  EXPas.append(EXP)
  RP=-0.25*(numpy.dot(Sm,numpy.dot(KP[0],PP[0])) + numpy.dot(PP[0],numpy.dot(KP[0],Sm)))
  RPas.append(RP)
  test = numpy.dot(PP[0],numpy.dot(S,PP[0]))-PP[0] +  numpy.dot(PP[1],numpy.dot(S,PP[1]))-PP[1] 
  print(imo,' ',numpy.sum(test*test))
 for imo in range(Nb):
  PP = numpy.zeros_like(P)
  PP[1] = numpy.outer(mobsl[:,imo],mobsl[:,imo])
  PPbs.append(PP)
  KP=ks.get_k(dm=PP)
  EXP=-0.5*numpy.einsum('sij,sij->',PP,KP)
  EXPbs.append(EXP)
  RP=-0.25*(numpy.dot(Sm,numpy.dot(KP[1],PP[1])) + numpy.dot(PP[1],numpy.dot(KP[1],Sm)))
  RPbs.append(RP)
  test = numpy.dot(PP[0],numpy.dot(S,PP[0]))-PP[0] +  numpy.dot(PP[1],numpy.dot(S,PP[1]))-PP[1] 
  print(imo,' ',numpy.sum(test*test))

 print('SCF Done: E = %12.6f Hartree HF '%(Eother+EX))

 # Loop over XC functionals 
 for xc in ('MGGA_X_R2SCAN,MGGA_C_R2SCAN',):
   x=xc.split(',')[0]
   x+=','
   EPZPas = [0] * Na
   EPZPbs = [0] * Nb
   ELHPas = [0] * Na
   ELHPbs = [0] * Nb
   ks=dft.UKS(m,xc=xc)
   ks.grids.level=8

   lamvals=[0.25,.5,1,2,4]
   # Test the local-hybrid t-LMF and the local-hybrid-like LHSIC mixing function
   # TLMF: (tau_W/tau)^lambda
   # SICLMF: ([sum i] exi/ex)^lambda 

   # Buffers for DFT integrated quantities 
   EX2=0
   EXCSL=0
   EXSL=0
   ETLMF = [0]*len(lamvals)
   ESICLMF = [0]*len(lamvals)

   hermi=1 
   ni = ks._numint
   xctype1=ni._xc_type(xc)
   ao_deriv1=0
   if xctype1 == 'GGA':
     ao_deriv1=1
   elif xctype1 == 'MGGA':
     ao_deriv1=1
   xctype2='MGGA' # So we can compute tauW/tau even for an LDA or GGA calculation 
   ao_deriv2=1
   nao=m.nao
   tiny = 0.00000000001
   huge = 10000.

   # Makers for DFT densities, density gradients, etc.
   exctype = 'LDA' 
   make_rhoa, nset = ni._gen_rho_evaluator(m, [P[0]], hermi, False, ks.grids)[:2]
   make_rhob       = ni._gen_rho_evaluator(m, [P[1]], hermi, False, ks.grids)[0]
   make_exfa = ni._gen_rho_evaluator(m, [R[0]], hermi, False, ks.grids)[0]
   make_exfb = ni._gen_rho_evaluator(m, [R[1]], hermi, False, ks.grids)[0]
   make_rhopas=[]
   make_rhopbs=[]
   make_expas=[]
   make_expbs=[]
   for imo in range(Na):
    make_rhop= ni._gen_rho_evaluator(m, [PPas[imo][0]], hermi, False, ks.grids)[0]
    make_exp = ni._gen_rho_evaluator(m, [RPas[imo]], hermi, False, ks.grids)[0]
    make_rhopas.append(make_rhop)
    make_expas.append(make_exp)
   for imo in range(Nb):
    make_rhop= ni._gen_rho_evaluator(m, [PPbs[imo][1]], hermi, False, ks.grids)[0]
    make_exp = ni._gen_rho_evaluator(m, [RPbs[imo]], hermi, False, ks.grids)[0]
    make_rhopbs.append(make_rhop)
    make_expbs.append(make_exp)

   # Loop over batches 
   for aos2, mask, weight, coords in ni.block_loop(m, ks.grids, nao, ao_deriv2, max_memory=2000):

       # Exact exchange 
       aosex=aos2[0]
       exa = make_exfa(0, aosex, mask, exctype)
       exb = make_exfb(0,aosex,mask,exctype)
       ex=exa+exb
       exa[exa>-tiny]=-tiny
       exb[exb>-tiny]=-tiny
       ex[ex>-tiny]=-tiny
       EX2 = EX2 + numpy.dot(ex,weight)
 
       # Make rho
       aos1 = aos2
       if(ao_deriv1<1):
           aos1 = aos2[0]
       rho_a1 = make_rhoa(0, aos1, mask, xctype1)
       rho_a2 = make_rhoa(0, aos2, mask, xctype2)
       rho_b1 = make_rhob(0, aos1, mask, xctype1)
       rho_b2 = make_rhob(0, aos2, mask, xctype2)
       nrho,ngrid = rho_a2.shape 
       rho_b2[0,rho_b2[0]<tiny]=tiny
       rho_a2[0,rho_a2[0]<tiny]=tiny
       if(len(rho_b1.shape)>1):
         rho_b1[0,rho_b1[0]<tiny]=tiny
         rhob = rho_b1[0]
       else:
         rho_b1[rho_b1<tiny]=tiny
         rhob = rho_b1
       if(len(rho_a1.shape)>1):
         rho_a1[0,rho_a1[0]<tiny]=tiny
         rhoa = rho_a1[0]
       else:
         rho_a1[rho_a1<tiny]=tiny
         rhoa = rho_a1


       # SL X and XC
       rho = (rho_a1, rho_b1)
       excsl = ni.eval_xc_eff(xc, rho, deriv=0, xctype=xctype1)[0]
       excsl = excsl*(rhoa+rhob) 
       exsl = ni.eval_xc_eff(x, rho, deriv=0, xctype=xctype1)[0]
       exsl = exsl*(rhoa+rhob) 
       EXCSL = EXCSL + numpy.dot(excsl,weight)
       EXSL = EXSL + numpy.dot(exsl,weight)

       # t-LMF 
       rho = (rho_a2, rho_b2)
       gsq = (rho[0][1]+rho[1][1])**2+(rho[0][2]+rho[1][2])**2+(rho[0][3]+rho[1][3])**2
       r = rho[0][0] + rho[1][0]
       r = numpy.maximum(r,1e-10*numpy.ones_like(r))
       t = rho[0][4] + rho[1][4]
       t = numpy.maximum(t,1e-10*numpy.ones_like(t))
       tu = (3/10)*(6*math.pi**2)**(2./3)*r**(5./3.)
       tw = (gsq/(8*r))
       twt = (gsq/(8*r*t))
       twt[twt<tiny]=tiny
       twt[twt>1]=1

       # SIC-LMF 
       siclmf=numpy.zeros_like(ex)
       for imo in range(Na):
         expr=make_expas[imo](0, aosex, mask, exctype)
         siclmf = siclmf+expr
       for imo in range(Nb):
         expr=make_expbs[imo](0, aosex, mask, exctype)
         siclmf = siclmf+expr
       siclmf = siclmf/ex 
       siclmf[siclmf<tiny]=tiny
       siclmf[siclmf>1]=1

       # Assemble energies 
       d=ex-exsl
       for i in range(len(lamvals)):
         l=lamvals[i]
         ETLMF[i]=ETLMF[i]+numpy.dot(weight,d*twt**l)
         ESICLMF[i]=ESICLMF[i]+numpy.dot(weight,d*siclmf**l)

   # Print results 
   ECSL = EXCSL - EXSL 
   print('SCF Done: E = %12.6f Hartree DFT %s '%(Eother+EXCSL,xc))
   print('SCF Done: E = %12.6f Hartree HFDFT %s '%(Eother+EX+ECSL,xc))
   for ik in range(len(lamvals)):
     print('SCF Done: E = %12.6f Hartree TLMF  %.2f %s '%(Eother+EXCSL+ETLMF[ik],lamvals[ik],xc))
   for ik in range(len(lamvals)):
     print('SCF Done: E = %12.6f Hartree SICLMF  %.2f %s '%(Eother+EXCSL+ESICLMF[ik],lamvals[ik],xc))
