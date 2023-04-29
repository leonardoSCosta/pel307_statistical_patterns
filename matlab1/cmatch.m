function nok = cmatch(X, ng, n)
% nok=cmatch(X,ng,n)
% Number of correct group (cluster) classification matchings.
%
% X - Column vector of group matchings.
% ng- Number of groups.
% n - Number of samples per group (cluster).
%
% Obs : Samples of same group (cluster) must be placed together in X.
%
% Carlos Thomaz, DEE-PUC/RIO, 20/05/1998.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargin ~= 3, error('Requires three input arguments.') , end

if (n <= 0), error('Number of samples invalid.'),end

%-------------------------------------------------------------------------------
% Computation
%-------------------------------------------------------------------------------

nok = 0;
s   = 1;

for i = 1 : ng
  for j = s : sum(n(1:i))
    if (X(j,:)==i), nok = nok + 1; end
  end
  s = s + n(i);
end

%-------------------------------------------------------------------------------
