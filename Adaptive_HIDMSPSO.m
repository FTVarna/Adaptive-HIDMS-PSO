function fmin = Adaptive_HIDMSPSO(fhd, fId, n, d, range)
% HIDMS-PSO Algorithm with an Adaptive Topological Structure.
% Implemented by Fevzi Tugrul Varna, University of Sussex.
% F. T. Varna and P. Husbands, IEEE SSCI, Orlando, FL, USA, 2021, pp. 1-8.
% https://doi.org/10.1109/SSCI50451.2021.9660115
%
% fhd evaluates the d-by-n matrix of particle positions and returns one cost
% per particle. fmin is the lowest personal-best cost found during the run.

% Half the swarm forms four-particle units. The movement rules access a
% second unit and the formation table contains five rows.
if ~isscalar(n) || rem(n, 8) ~= 0 || n < 16 || n > 40
    error('Adaptive_HIDMSPSO:PopulationSize', ...
        'The supplied formations support populations of 16, 24, 32 or 40.');
end

rand('seed', sum(100 * clock));  % Retain the original time-based generator.
showProgress = true;
Tmax = (10^4 * d) / n;
steps = 1:Tmax;
baseWeight = 0.99 + (0.2 - 0.99) * (1 ./ (1 + exp(-5 * (2 * steps / Tmax - 1))));
higherWeight = min(baseWeight + 0.15, 0.99);
lowerWeight = max(baseWeight - 0.15, 0.20);
accelerationChange = steps * 2 / Tmax;
c1 = 2.5 - accelerationChange;
c2 = 0.5 + accelerationChange;

LB = range(1);
UB = range(2);
maxVelocity = 0.15 * (UB - LB);
nMembers = n / 2;
nUnits = nMembers / 4;
units = reshape(randperm(nMembers), nUnits, 4);

% Membership and slots stay fixed when the role formations change.
unitOf = zeros(1, nMembers);
slotOf = zeros(1, nMembers);
for slot = 1:4
    unitOf(units(:,slot)) = 1:nUnits;
    slotOf(units(:,slot)) = slot;
end
% The dissimilarity rule uses these column numbers as row indices into X.
candidateRows = find(units(2,:) > 1);
masterPhase = true;
[roles, topology] = phaseFormation(masterPhase, nUnits);

V = zeros(n, d);
X = unifrnd(LB, UB, [n d]);
PX = X;
F = feval(fhd, X', fId);
PF = F;
GX = [];
GF = Inf;
for i = 1:n
    if PF(i) < GF
        GF = PF(i);
        GX = PX(i,:);
    end
end

for t = steps
    if mod(t, 100) == 0
        masterPhase = ~masterPhase;
        [roles, topology] = phaseFormation(masterPhase, nUnits);
    end
    meanFitness = mean(F);
    useUnits = t <= 0.9 * Tmax;
    if useUnits
        mutationDecay = (1 - t / Tmax)^5;
    end

    % Positions change in particle order. Fitness is refreshed after the swarm moves.
    for i = 1:n
        if F(i) >= meanFitness
            w = higherWeight(t);
        else
            w = lowerWeight(t);
        end

        if useUnits && i <= nMembers
            unit = unitOf(i);
            [first, second, r1, r2] = unitGuides(X, PX(i,:), F, units, ...
                unit, slotOf(i), roles(unit,:), topology(unit), candidateRows, d);
        else
            first = PX(i,:);
            second = GX;
            r1 = rand(1, d);
            r2 = rand(1, d);
        end

        velocity = w * V(i,:) + c1(t) * r1 .* (first - X(i,:)) ...
                              + c2(t) * r2 .* (second - X(i,:));
        V(i,:) = min(max(velocity, -maxVelocity), maxVelocity);
        position = X(i,:) + V(i,:);
        if useUnits
            position = mutatePosition(position, LB, UB, mutationDecay);
        end
        X(i,:) = min(max(position, LB), UB);
    end

    F = feval(fhd, X', fId);
    for i = 1:n
        if F(i) < PF(i)
            PF(i) = F(i);
            PX(i,:) = X(i,:);
        end
        if PF(i) < GF
            GF = PF(i);
            GX = PX(i,:);
        end
    end
    if showProgress
        disp(['Iteration ' num2str(t) ': best cost = ' num2str(GF)]);
    end
end
fmin = GF;
end

function [roles, topology] = phaseFormation(masterPhase, nUnits)
if masterPhase
    roles = [1 1 1 1; 1 1 4 3; 1 1 2 2; 1 1 1 3; ...
             1 1 randi([1 4]) randi([1 4])];
else
    roles = [1 2 3 4; 1 2 2 3; 2 2 3 4; 1 3 4 4; ...
             2 3 randi([2 4]) randi([2 4])];
end

% The supplied subordinate flags start at zero and can only be set by a
% particle already flagged. Roles therefore stay fixed between phase changes.
topology = zeros(1, nUnits);
for u = 1:nUnits
    row = roles(u,:);
    masters = nnz(row == 1);
    slaveTypes = numel(unique(row(row > 1)));
    if masters == 0
        topology(u) = 4;
    elseif masters == 4
        topology(u) = 5;
    elseif masters == 3
        topology(u) = 8;
    elseif masters == 1 && slaveTypes == 3
        topology(u) = 1;
    elseif masters == 1 && slaveTypes == 2
        topology(u) = 2;
    elseif slaveTypes == 1
        topology(u) = 7;
    else
        topology(u) = 6;
    end
end
end

function [first, second, r1, r2] = unitGuides(X, personalBest, F, units, ...
    unit, slot, roles, topology, candidateRows, d)
first = personalBest;
members = units(unit,:);

if topology == 4 || topology == 5
    members(slot) = [];
    second = mean(X(members,:));
    r1 = rand(1, d);
    r2 = rand(1, d);
    return
end

% Slot one executes the master's movement rule. The formation's role codes
% determine which members can serve as master or slave guides.
if slot == 1
    behaviour = randi([1 3]);
    if topology == 1
        remote = otherUnit(size(units,1), unit);
    end
else
    behaviour = randi([0 1]);
end

% Only a topology-1 master draws its remote unit before the velocity weights.
r1 = rand(1, d);
r2 = rand(1, d);

if slot ~= 1
    if behaviour == 1
        remote = otherUnit(size(units,1), unit);
        second = X(units(remote,slot),:);
    else
        masters = members(roles == 1);
        if topology >= 6
            second = X(masters(randi([1 numel(masters)])),:);
        else
            second = X(masters,:);
        end
    end
elseif topology == 1 || topology == 2
    if topology == 2
        remote = otherUnit(size(units,1), unit);
    end
    switch behaviour
        case 1
            if topology == 1
                second = mean(X(units(remote,:),:));
            else
                % Original linear indexing selects one particle; mean gives a scalar.
                second = mean(X(units(remote,1),:));
            end
        case 2
            second = X(units(remote,1),:);
        case 3
            first = mean(X(members(2:4),:));
            second = X(units(remote,1),:);
    end
else
    slaves = members(roles > 1);
    switch behaviour
        case 1
            % The winning candidate's ordinal selects a slot in the current unit.
            scores = zeros(1, numel(candidateRows));
            for k = 1:numel(candidateRows)
                scores(k) = immse(X(members(1),:), X(candidateRows(k),:));
            end
            [~, winner] = max(scores);
            second = X(members(winner),:);
        case 2
            [~, best] = min(F(slaves));
            second = X(slaves(best),:);
        case 3
            % Preserve MATLAB's default mean dimension for a single slave.
            second = mean(X(slaves,:));
    end
end
end

function remote = otherUnit(count, current)
% The first member of the original permutation left after excluding current.
order = randperm(count);
remote = order(1);
if remote == current
    remote = order(2);
end
end

function position = mutatePosition(position, LB, UB, decay)
d = numel(position);
for j = 1:d
    if rand < 0.1
        % The original diagonal matrix consumed d draws for this coordinate.
        draws = rand(1, d);
        if round(rand) == 0
            position(j) = position(j) + draws(j) * (UB - position(j)) * decay;
        else
            position(j) = position(j) - draws(j) * (position(j) - LB) * decay;
        end
    end
end
end

