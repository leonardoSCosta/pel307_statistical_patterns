function Y = meang2(X,n)
%
% Y=meang2(X,n)
% Mean's Group (cluster) values.
%
% X - Matrix of samples, whose each line points to a sample data.
% n - Number of samples per group (cluster).
%
% Obs : Samples of same group (cluster) must be placed together in X.
%
% Carlos Thomaz, DEE-PUC/RIO, 07/05/1998.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargin  ~= 2, error('Requires two input arguments.') , end

if (n <= 0), error('Number of samples invalid.'),end

%-------------------------------------------------------------------------------
% Computation of mean's (centroid's) group.
%-------------------------------------------------------------------------------

m  = size(X, 1);
ng = size(n, 2); % Number of groups (clusters)
s  = 1;          % Sample

Yaux = zeros(ng, size(X, 2));
Y = Yaux;

for i = 1 : ng
  k = 1;

  for j = s : sum(n(1:i))
    Yaux(k, :) = X(j, :);
    k = k + 1;
  end

  s = s + n(i);
  Y(i, :) = mean(Yaux);

  clear Yaux;
end

%-------------------------------------------------------------------------------
