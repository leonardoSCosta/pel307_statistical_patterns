function bw = smix(X,Sp,Sg,ns)
% bw = smix(X,Sp,Sg,ns)
% The value of the mixing parameter w is selected so that a best fit to the
% training samples is achieved, in the sense that the average likelihood of
% omitted samples is maximized (Leave One Out Likelihood - LOOL).
% The mixing parameter is optimized according to the following estimation:
%
%      +---------------------------------------------------------+
%      |  Smix = w * Sp + (1-w) * Sg,  where and 0<= w <=1       |
%      +---------------------------------------------------------+
%
% Output
% bw  - The best LOOL mixing parameter.
%
% Input 
% X  - Matrix of training samples from group g whose each row is a sample.
% Sp - Spooled (common) covariance matrix.
% Sg - Sample group covariance matrix.
% ns - Number of classes (groups) considered.
%
% Reference:
% J.P. Hoffbeck and D.A. Landgrebe,
% Covariance Matrix Estimation and Classification with Limited Traning Data
% IEEE Pami, vol. 18, no. 7, pp. 763-767, July 1996.
%
% Carlos Thomaz, DoC-IC/London, 20-dec-2000.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargin ~= 4, error('Requires four input arguments.') , end
if (ns < 1), error('Invalid number of subjects.'),end

%-------------------------------------------------------------------------------
% Initialization
%-------------------------------------------------------------------------------

bw = 1;                                     % The best mixing parameter
llm= -inf;                                  % Initialization,llm is LOOL max.
W  = 20;                                    % Number of values of parameter w.

%-------------------------------------------------------------------------------
% Leave one out likelihood computation
% The computation is repeated for several values of w, and the value with the
% highest average log likelihood (ll) is selected.
%-------------------------------------------------------------------------------

nt= size(X,1);                               % Number of training samples
m = mean(X,1);                               % Mean of training samples

for i = 1:W

  ll= 0;
  w = i/W;

  G = (((1-w)*(nt-1)/(nt-2)) + (w/(ns*(nt-2))))*Sg + w*Sp;
  Gi= inv(G);
  Gd= det(G);

  k1= (nt/((nt-2)*(nt-1)))*(1-w*(ns-1)/ns);

  for j = 1:size(X,1)
    xj = X(j,:);
    d  = (xj-m)*Gi*(xj-m)';
    dj = -(1/2)*log(Gd*(1-k1*d)) - (1/2)*((nt/(nt-1))^2)*(d/(1-k1*d));
    ll = ll + dj;
  end

  lli = ll/nt;
  if imag(lli)~=0, error('Lool calculation has unstable values.');end

  if (lli > llm)
    llm= lli;
    bw = w;
  end

end

%-------------------------------------------------------------------------------
