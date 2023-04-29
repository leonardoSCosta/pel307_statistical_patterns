function Y = repeatc(X, n)
%
% Y=repeatc(X, n)
% Builds a matrix X by repeating each column of matrix Y n times.
%
% Carlos Thomaz, DEE-PUC/RIO, 03/04/1998.
%-------------------------------------------------------------------------------

c = size(X,2);
k = 1;
Y = zeros(size(X, 1), c);

for i = 1 : c
  nC = n(i)
  for j = 1 : nC
    Y(:, k) = X(:, i);
	k = k + 1;
  end
end

%-------------------------------------------------------------------------------
