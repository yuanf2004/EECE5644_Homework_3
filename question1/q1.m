function q1()
    rng(2025);

    num_classes = 4;

    % each class mean
    mean_vectors = [
        0.0, 0.0, 0.0;
        2.0, 2.0, 0.0;
        0.0, 2.0, 2.0;
        2.0, 0.0, 2.0
        ];

    % cov matrix for each class
    cov_matrices = repmat(diag([1.1, 1.1, 1.1]), [1, 1, num_classes]);

    %% generate required datasets

    [x_train_100, y_train_100] = generate_data(100, mean_vectors, cov_matrices);
    [x_train_500, y_train_500] = generate_data(500, mean_vectors, cov_matrices);
    [x_train_1000, y_train_1000] = generate_data(1000, mean_vectors, cov_matrices);
    [x_train_5000, y_train_5000] = generate_data(5000, mean_vectors, cov_matrices);
    [x_train_10000, y_train_10000] = generate_data(10000, mean_vectors, cov_matrices);
    [x_test, y_test] = generate_data(100000, mean_vectors, cov_matrices);

    % loop over all training sizes
    samples = [100 500 1000 5000 10000];
    x_train_all = {x_train_100, x_train_500, x_train_1000, x_train_5000, x_train_10000};
    y_train_all = {y_train_100, y_train_500, y_train_1000, y_train_5000, y_train_10000};

    perceptrons = [10 20 50 100];
    max_epochs = 100;
    % mini batches for program run efficiency
    mb = 32;
    % reinit mlp weights randomly for retraining
    restarts = 5;

    best_hiddens  = zeros(size(samples));
    test_err_rates = zeros(size(samples));

    %% cross validation + training loop for all datasets 

    for i = 1:numel(samples)
        xi = x_train_all{i}; 
        yi = y_train_all{i};

        % 10 fold cross validation model order selection
        best_hidden_i = cross_val_model_order(xi, yi, perceptrons, max_epochs, mb);
        best_hiddens(i) = best_hidden_i;

        % train final MLP and track test-set classification error
        test_err_i = performance_assessment(xi, yi, x_test, y_test, best_hidden_i, max_epochs, mb, restarts);
        test_err_rates(i) = test_err_i;

        fprintf('N=%5d , Best P=%3d , Test P(error)=%.4f\n', samples(i), best_hidden_i, test_err_i);

    end

    % compare theoretical vs mlp classifier error
    theoretical_error = theor_optimal_classifier(x_test, y_test, mean_vectors, cov_matrices);
    fprintf('Theoretical optimal classifier error: %.4f\n', theoretical_error);

    %% plot 

    figure;
    semilogx(samples, test_err_rates, '-o', 'LineWidth', 1.5); hold on;
    yline(theoretical_error, '--', 'Theoretical error', 'LabelHorizontalAlignment','left');
    grid on;
    xlabel('Training Samples');
    ylabel('Test P(error)');
    title('MLP Test Error vs Training Size (w/ Theoretical Error)');
    xlim([min(samples)*0.9, max(samples)*1.1]);    
end

%% helper functions

function [x, y] = generate_data(num_samples, mean_vectors, cov_matrices)
% generate data
    num_classes = size(mean_vectors, 1);

    % enforce uniform class priors by ensuring equal sample numbers
    base = floor(num_samples / num_classes);
    remainder = mod(num_samples, num_classes);
    counts = base * ones(1, num_classes);
    counts(1:remainder) = counts(1:remainder) + 1;

    num_features = size(mean_vectors, 2);
    csamples_list = zeros(num_samples, num_features);
    clabels_list = zeros(num_samples, 1);
    idx_start = 1;

    % generate samples for each class
    for c = 1:num_classes
        num_csamples = counts(c);
        range_end = idx_start + num_csamples - 1;
        
        % generate gaussian samples
        csamples = mvnrnd(mean_vectors(c, :), cov_matrices(:, :, c), num_csamples);
        clabels = c * ones(num_csamples, 1);

        csamples_list(idx_start:range_end, :) = csamples;
        clabels_list(idx_start:range_end) = clabels;

        idx_start = range_end + 1;
    end

    % shuffle for random order to prevent bias
    idx = randperm(num_samples);
    x = csamples_list(idx, :);
    y = clabels_list(idx);
end

function layers = build_mlp(inputs, hidden_perceptrons, outputs)
% define many multilayer perceptrons (MLP) architecture

    % try leakyReluLayer if doesnt work
    % use ELU activation function 
    act_layer = eluLayer("Name", "elu");

    % input -> fc(perceptrons) -> elu -> fc(output classes) -> softmax
    layers = [
        featureInputLayer(inputs, "Normalization", "zscore", "Name", "input")
        fullyConnectedLayer(hidden_perceptrons, "Name", "fc1")
        act_layer
        fullyConnectedLayer(outputs,"Name","fc2")
        softmaxLayer("Name","softmax")
        classificationLayer("Name","ce")
    ];
end

function best_perceptrons = cross_val_model_order(x, y, pgrid, epochs, mb)
% perform 10-fold cross-validation over hidden layer sizes
% find optimal num perceptrons to minimize classification error

    % ensure categorical labels
    if ~iscategorical(y)
        y = categorical(string(y));
    end
    
    % 10 fold
    K = 10; 
    cvp = cvpartition(y, "KFold", K, "Stratify", true);

    num_inputs  = size(x, 2);
    num_outputs = numel(categories(y));

    % average fold error
    avg_err = zeros(numel(pgrid), 1);

    % 10 fold cross val over multiple model configs
    % find best num P for mlp hidden layer
    for i = 1:numel(pgrid)
        hidden_units = pgrid(i);
        fold_err = zeros(K,1);

        for k = 1:K
            train_idx = training(cvp, k);
            valid_idx = test(cvp, k);

            xtr = x(train_idx, :);
            ytr = y(train_idx);
            xva = x(valid_idx, :);
            yva = y(valid_idx);

            % build MLP for this P
            layers = build_mlp(num_inputs, hidden_units, num_outputs);

            opts = trainingOptions("adam", ...
                "InitialLearnRate", 1e-3, ...
                "L2Regularization", 1e-4, ...
                "MiniBatchSize", mb, ...
                "MaxEpochs", epochs, ...
                "Shuffle", "every-epoch", ...
                "Verbose", false, ...
                "ExecutionEnvironment","auto");

            net = trainNetwork(xtr, ytr, layers, opts);

            % validation classification error
            y_pred = classify(net, xva);
            fold_err(k) = mean(y_pred ~= yva);
        end

        avg_err(i) = mean(fold_err);
        fprintf('P=%d , 10-fold CV error=%.4f\n', hidden_units, avg_err(i));
    end

    % pick best model order
    [~, best_idx] = min(avg_err);
    best_perceptrons = pgrid(best_idx);
end

function err = theor_optimal_classifier(x, y_true, mean_vectors, cov_matrices, priors)
% implement MAP classification rule w/ known true class-conditional Gaussian distrs.
    [num_classes, ~] = size(mean_vectors);
    num_samples = size(x, 1);

    % assume uniform distr if no prior given
    if nargin < 5 || isempty(priors)
        priors = ones(1, num_classes) / num_classes;
    end

    log_post = zeros(num_samples, num_classes);

    % compute log posterior for each class and sample 
    for c = 1:num_classes
        cmean  = mean_vectors(c, :);
        ccov = cov_matrices(:, :, c);

        % log likelihood for class c, realmin added for stability
        log_likelihood = log(mvnpdf(x, cmean, ccov) + realmin);

        % combine w/ log prior to get log post
        log_post(:, c) = log(priors(c)) + log_likelihood;
    end

    % pick class w/ max log-post for MAP
    [~, predicted_labels] = max(log_post, [], 2);

    % empirical Pclassification_error
    err = mean(predicted_labels ~= y_true);
end

function [test_err, best_train_ce] = performance_assessment(...
    x_train, y_train, x_test, y_test, hidden_units, max_epochs, mb, num_restarts)
% train the final MLP on full training set w/ best P + multiple restarts
% performance assessment for empirical test set classification error

    % ensure categorical labels
    if ~iscategorical(y_train), y_train_cat = categorical(string(y_train)); else, y_train_cat = y_train; end
    if ~iscategorical(y_test),  y_test_cat  = categorical(string(y_test));  else, y_test_cat  = y_test;  end

    num_inputs  = size(x_train, 2);
    num_outputs = numel(categories(y_train_cat));

    % build layers once, reuse across restarts
    layers = build_mlp(num_inputs, hidden_units, num_outputs);

    opts = trainingOptions("adam", ...
        "InitialLearnRate", 1e-3, ...
        "L2Regularization", 1e-4, ...
        "MiniBatchSize", mb, ...
        "MaxEpochs", max_epochs, ...
        "Shuffle", "every-epoch", ...
        "Verbose", false);

    best_net = [];
    best_train_ce = inf;

    for r = 1:num_restarts
        rng(2025 + r);

        % train a model
        net = trainNetwork(x_train, y_train_cat, layers, opts);

        % measure training cross-entropy loss
        p_post = predict(net, x_train);                     
        idx = sub2ind(size(p_post), (1:size(p_post,1))', double(grp2idx(y_train_cat)));
        ce = mean(-log(max(p_post(idx), eps)));         

        % update best model
        if ce < best_train_ce
            best_train_ce = ce;
            best_net = net;
        end
    end

    % final test set performance w/ best restart
    y_pred_test = classify(best_net, x_test);
    test_err  = mean(y_pred_test ~= y_test_cat);
end