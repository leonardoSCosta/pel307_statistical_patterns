function [bw,bw3,tt] = looc(X,Sc,Sg,ns)
% [bw,bw3,tt] = looc(X,Sc,Sg,ns)
% The value of the mixing parameter w is selected so that a best fit to the
% training samples is achieved, in the sense that the average likelihood of
% omitted samples is maximized (Leave One Out Likelihood - LOOL).
% The mixing parameter is optimized according to the following estimation:
%
%  +----------------------------------------------------------------------+
%  |  Slooc = w1*diag(Sg) + w2*Sg + w3*Sc + w4*diag(Sc), where sum(wi)=1  |
%  +----------------------------------------------------------------------+
%
% Output
% bw  - The best LOOC mixing vector.
% bw3 - The best LOOC mixing parameter.
% tt  - CPU total time in seconds of w calculation.
%
% Input 
% X  - Matrix of training samples from group g whose each row is a sample.
% Sc - Common covariance matrix (Sc=Sum(Si)/ns).
% Sg - Sample group covariance matrix.
% ns - Number of classes (groups) considered.
%
% Reference:
% J.P. Hoffbeck and D.A. Landgrebe,
% Covariance Matrix Estimation and Classification with Limited Traning Data
% IEEE Pami, vol. 18, no. 7, pp. 763-767, July 1996.
%
% Carlos Thomaz, DoC-IC/London, 05-jul-2001.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargin ~= 4, error('Requires four input arguments.') , end
if (ns < 1), error('Invalid number of subjects.'),end

%-------------------------------------------------------------------------------
% Initialization
%-------------------------------------------------------------------------------

llm= -inf;                                  % Initialization,llm is LOOL max.
w  = zeros(1,4);                            % w1,w2,w3 and w4
st = 0.25;                                  % Grid step (parameters)

%-------------------------------------------------------------------------------
% Leave one out likelihood computation
% The computation is repeated for several values of w, and the value with the
% highest average log likelihood (ll) is selected.
%-------------------------------------------------------------------------------

nt= size(X,1);                               % Number of training samples
p = size(X,2);                               % Number of parameters
m = mean(X,1);                               % Mean of training samples

t0= cputime;                                 % Cpu total time LOOC calculation

for i = 0:st:3

  ll= 0;
  w3= i;

  if (i <= 1), w(1)=1-i; w(2)=i; w(3)=0; w(4)=0; end
  if (i > 1) & (i <= 2), w(1)=0; w(2)=2-i; w(3)=i-1; w(4)=0; end
  if (i > 2), w(1)=0; w(2)=0; w(3)=3-i; w(4)=i-2; end

  if ~((i == 1) & ((nt-2) < p))              % Singularity of Sg
     for j = 1:nt
       xj = X(j,:);
       Sgj= ((nt-1)/(nt-2))*(Sg-(nt/((nt-1)^2))*((xj-m)'*(xj-m)));
       Scj= Sc - (1/ns)*Sg + (1/ns)*Sgj;
       mj = (nt*m-xj)/(nt-1);

       Gj = w(1)*diag(diag(Sgj)) + w(2)*Sgj + w(3)*Scj + w(4)*diag(diag(Scj));

       if (rank(Gj)==p)
          dj = -(1/2)*log(det(Gj)) - (1/2)*(xj-mj)*(inv(Gj))*(xj-mj)';
          ll = ll + dj;
       end
     end
  else
     ll = ll + (-inf);
  end

  lli = ll/nt;
  if imag(lli)~=0, error('Looc calculation has unstable values.');end
  if (lli > llm), llm=lli; bw=w; bw3=w3; end

end

tt = cputime - t0;

%-------------------------------------------------------------------------------
