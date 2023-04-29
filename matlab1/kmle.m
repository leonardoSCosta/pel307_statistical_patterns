function [S,tt] = kmle(Sg,k)
% [S,tt]=kmle(Sg,k)
% A covariance matrix approximation is done by replacing (p-k) small eigenvalues
% by a constant which is estimated by the maximum likelihood estimation.
%
% Output
% S  - New approximation for sample group covariance matrix.
% tt - CPU total time in seconds of KMLE calculation.
%
% Input 
% Sg - Sample group covariance matrix (p x p).
% k  - Number of eigenvalues to preserve.
%
% Reference:
% Shin'ichiro Omachi, Fang Sun and Hirotomo Aso
% A New Approximation Method of the Quadratic Discriminant Function,
% LNCS 1876, pp. 601-610, 2000.
%
% Carlos Thomaz, DoC-IC/London, 04-oct-2001.

%-------------------------------------------------------------------------------
% Initialisation/Validation
%-------------------------------------------------------------------------------

p = size(Sg,1);                             % Number of variables (dimension)

if nargin ~= 2, error('Requires two input arguments.'), end
if (k >= p), error('Number of small eigenvalues (k) invalid.'), end

%-------------------------------------------------------------------------------
% Covariance Matrix approximation
%-------------------------------------------------------------------------------

t0 = cputime;                               % CPU time of KMLE

[Qg,Dg] = eig(Sg);                          % Eigenvectors/values of Sg
[Ks,Ki] = sort(diag(Dg));                   % Sg eigenvalues ordering
Ki = flipud(Ki);                            % Descending order
Qg = Qg(:,Ki(1:p));                         % Sg eigenvectors descending order
Dg = flipud(Ks);                            % Sg eigenvalues descending order

ol = Dg(1:k);                               % Original lambdas (eigenvalues)
nl = (sum(Dg(k+1:p))/(p-k))*ones(1,(p-k));  % New lambdas
nDg= diag([ol;nl']);                        % New Sg eigenvalues

S = Qg*nDg*Qg';                             % New covariance approximation

tt= cputime - t0;                           % CPU total time of KMLE

%-------------------------------------------------------------------------------
