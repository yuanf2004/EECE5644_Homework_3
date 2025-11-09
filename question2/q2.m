function q2()

    rng(2025);

    %% parameters

    % 4 diff means
    means = [0 0; 1.2 1.2; -2 2; 2 -2];

    % 4 diff covs 
    covariances(:,:,1) = [1 0; 0 1];
    covariances(:,:,2) = [1 0.5; 0.5 1];
    covariances(:,:,3) = [0.5 0; 0 0.5];
    covariances(:,:,4) = [1 -0.3; -0.3 1];

    % 4 diff probs
    weights = [0.2 0.4 0.3 0.1];

    % create gmm 
    gm = gmdistribution(means, covariances, weights);

    % 10, 100, and 1000 sample datasets
    num_samples = [10, 100, 1000];

    %% generate datasets 

    % prellocate data to store random generated datasets
    data = cell(1, numel(num_samples));

    for i = 1:length(num_samples)
        data{i} = random(gm, num_samples(i));
    end 

    %% cross validation model selections

    max_components = 10;
    ntrials = 100;

    sr = zeros(numel(num_samples), max_components);

    for i = 1:numel(num_samples)
        Xi = data{i};
        % cap tested components by dataset size
        max_safe = min(max_components, size(Xi,1) - 1);
        sri = cross_validate_gmm(Xi, max_safe, ntrials);   
        % fill remaining w/ 0s for output
        sr(i, 1:max_safe) = sri;                         
    end 

    %% terminal output

    % selection rate table
    orders   = 1:max_components;
    rowNames = compose('N=%d', num_samples);
    varNames = compose('K%d', orders);
    T = array2table(sr, 'VariableNames', varNames, 'RowNames', rowNames);
    disp(T);

    % best GMM order for each N
    [~, bestOrders] = max(sr, [], 2);
    for i = 1:numel(num_samples)
        fprintf('Best model order for N=%d: %d components\n', num_samples(i), bestOrders(i));
    end

end

%% helper function

function sr = cross_validate_gmm(data, max_components, ntrials)
% use MLE for GMM w/ cross validation framework

    % 10 fold
    k = 10; 
    N = size(data, 1);
    
    model_sel_counts = zeros(1, max_components);

    for trial = 1:ntrials
        % set up cv framework
        cv = cvpartition(N, 'KFold', k); 
        avg_logl = zeros(1, max_components);

        for ncomp = 1:max_components
            fold_logl = zeros(1, k);

            for fold = 1:k
                % split into training and test sets
                train_idx = training(cv, fold);
                test_idx  = test(cv, fold);
                x_train = data(train_idx, :);
                x_test  = data(test_idx, :);

                % prep for EM based MLE
                num_train_samples = sum(train_idx);                
                % edge case handler if too little samples per component
                valid_ncomp = min(ncomp, num_train_samples - 1); 

                if valid_ncomp < 1
                    % skip if not enough data
                    fold_logl(fold) = -inf;            
                    continue;
                end

                % train GMM w/ fitgmdist
                gm = fitgmdist(x_train, valid_ncomp, ...
                    'RegularizationValue', 1e-6, ...
                    'Options', statset('MaxIter', 100, 'Display', 'off'));

                % compute avg log likelihood
                fold_logl(fold) = mean(log(pdf(gm, x_test)));
            end

            avg_logl(ncomp) = mean(fold_logl);
        end

        % pick model w highest avg logl
        [~, bestOrder] = max(avg_logl);
        model_sel_counts(bestOrder) = model_sel_counts(bestOrder) + 1;
    end

    % convert counts to selection rates
    sr = model_sel_counts / ntrials;
end

