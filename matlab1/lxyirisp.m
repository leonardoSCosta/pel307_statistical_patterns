function [X,Y] = lXYirisp(nt,nv,rn)
% [X,Y]=lXYirisp(nt,nv,rn)
% Reads the Iris Plant Database (3 classes: setosa, versicolour and virginica).
% Each feature vector consists of 4 attributes and there are 150 iris instances
% (50 in each of three classes).
%
% Output
% X - Matrix of training set, whose each row indicates a training example.
% Y - Matrix of testing set, whose each column indicates a test example.
%
% Input
% nt     - Number of training examples.
% nv     - Number of test examples.
% rn     - Number of the random sample (samplern.rnd)
%
% Sources: R.A. Fisher (creator)
%
% Carlos Thomaz, DoC-IC/London, 11/oct/2001.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargout ~= 2, error('Requires two output arguments.'), end
if nargin  ~= 3, error('Requires three input arguments.'),  end

if (nt < 1) , error('Invalid number of training examples.'),end
if (nv < 0) , error('Invalid number of test examples.'),end
if (rn < 1) , error('Number of random sample rn invalid.'),end

%-------------------------------------------------------------------------------
% Initialization
%-------------------------------------------------------------------------------

eval(['load .\irisplant\sample' num2str(rn) '.rnd;'])
eval(['sample = sample' num2str(rn) ';'])

%-------------------------------------------------------------------------------
% Load randomly nt Training samples X and nv Test samples Y
%-------------------------------------------------------------------------------

S = load('.\irisplant\setosa.dat');
C = load('.\irisplant\versicol.dat');
V = load('.\irisplant\virginic.dat');

SX = S(sample(1,1:nt),1:4);
CX = C(sample(2,1:nt),1:4);
VX = V(sample(3,1:nt),1:4);

X = [SX;CX;VX];

SY = S(sample(1,nt+1:nt+nv),1:4);
CY = C(sample(2,nt+1:nt+nv),1:4);
VY = V(sample(3,nt+1:nt+nv),1:4);

Y = [SY;CY;VY];

%-------------------------------------------------------------------------------
