function [lba,gma,tt] = rda(X,ns,nt)
% [lba,gma,tt] = rda(X,ns,nt)
% The values of mixing parameters [lambda,gamma] are selected so that the
% leave-one-out classification accuracy (loss) is maximized (minimized).
% The mixing parameters are optimized according to the following estimation:
%
%+----------------------------------------------------------------------------+
%|     Srda = (1-g)*((1-l)*Sk+l*S)/Wl + (g/p)*trace(((1-l)*Sk+l*S)/Wl)*I      |
%+----------------------------------------------------------------------------+
%
% where
%
% Sk=(nt-1)*Sg, S=sum(Sk), Wl=(1-l)*nt+l*(nt*ns), p=size(X,2) and I=eye(p)
%
% Output
% lba - The best LOOL-RDA lambda mixing parameter.
% gma - The best LOOL-RDA gama mixing parameter.
% tt  - CPU total time in seconds of (lambda, gamma) calculation.
%
% Input
% X  - Matrix of training set, whose rows are observations.
% ns - Number of classes to classify.
% nt - Number of observations of each class.
%
% IMPORTANT : Observations of same group must be placed together in X.
%
% Reference:
% Jerome H. Friedman, Regularized Discriminant Analysis,
% Journal of the American Statistical Association,
% Vol. 84, no. 405, pp. 165-175, March 1989.
%
% Carlos Thomaz, DoC-IC/London, 10/jul/2001.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargin ~= 3, error('Requires three input arguments.') , end

if (ns <  1) , error('Invalid number of classes.'),end
if (nt <  1) , error('Invalid number of training observations.'),end

%-------------------------------------------------------------------------------
% Initialization
%-------------------------------------------------------------------------------

l = [0.000 0.125 0.354 0.650 1.000];  % Lambda grid suggested by Friedman work
g = [0.000 0.250 0.500 0.750 1.000];  % Gamma grid suggested by Friedman work

%-------------------------------------------------------------------------------
% Calculation of mean group (Mg), group (Sk) and within-group (S) matrices
%-------------------------------------------------------------------------------

Mg = meang2(X,nt);      % Matrix of group sample mean
S  = zeros(size(X,2));  % Sample within-group matrix
k  = 1;                 % Auxiliar index to calculate Sk and S

for i = 1:ns
  eval(['Sk' num2str(i) '= (nt(i)-1)*cov(X(k:sum(nt(1:i)),:));' ]);
  S = S + eval(['Sk' num2str(i)]);
  k = k + nt(i);
end

%-------------------------------------------------------------------------------
% Leave one out likelihood computation repeated for several [lambda,gama] pairs
% Value with the minimum misclassification (misc) loss is selected.
%-------------------------------------------------------------------------------
mmisc = inf;                         % Mininum misclassification
p = size(X,2);                       % Number of parameters
I = eye(p);                          % Identity matrix (pxp)
l1 = 1;                              % First lambda parameter
%if ((nt - 2) < p), l1 = 2; end       % LOOL biased small sample size

t0 = cputime;                        % Cpu total time for RDA covariance calc.

for i = l1 : size(l,2)
    for j = 1 : size(g,2)
        misc = 0;
        for v = 1 : size(X,1)
            dm = -inf;
            xv = X(v, :);
            for c = 1 : ns
                Wl = (1 - l(i)) * nt(c) + l(i) * sum(nt);
                cv = floor((v - 1) / nt(c)) + 1;
                Skv= eval(['Sk' num2str(cv)]);
                mv = Mg(cv,:);
                Skwv= ((nt(c) - 1)/(nt(c) - 2))*(Skv - (nt(c)/(nt(c) - 1))*(xv - mv)'*(xv - mv));
                Swv = S - Skv + Skwv;

                if (c==cv)
                   Wlc = Wl - 1;
                   Skc = Skwv;
                   m = (nt(c) * mv - xv)/(nt(c) - 1);
                else
                   Wlc = Wl - l(i);
                   Skc = eval(['Sk' num2str(c)]);
                   m = Mg(c,:);
                end
                Slc= (1-l(i))*Skc + l(i)*Swv;
                Gc = (1-g(j))*Slc/Wlc + (g(j)/p)*trace(Slc/Wlc)*I;

                dc= -(1/2)*log(det(Gc)) - (1/2)*(xv-m)*(inv(Gc))*(xv-m)';

                if (imag(dc)~=0),error('RDA calculation unstable.');end
                if (dc>dm), dm=dc; cs=c; end
            end
            if (cs~=cv),misc=misc+1;end
        end
        if (misc <= mmisc), mmisc=misc; lba=l(i); gma=g(j); end
    end
end

tt = cputime - t0;

%-------------------------------------------------------------------------------
