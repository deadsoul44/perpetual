# Internal helper: convert matrix or data.frame to column-major numeric matrix
# while preserving factor/character columns as 1-based category codes instead of
# coercing mixed data.frames to character/NA.
.prepare_perpetual_features <- function(x, factor_levels = NULL, is_train = FALSE) {
  if (is.data.frame(x)) {
    rows <- nrow(x)
    cols <- ncol(x)
    col_names <- colnames(x)
    if (is.null(col_names)) {
      col_names <- paste0("V", seq_len(cols))
    }
    num_cols <- vector("list", cols)
    cat_indices <- integer(0)
    if (is_train) {
      factor_levels <- list()
    }
    for (j in seq_len(cols)) {
      col <- x[[j]]
      cname <- col_names[[j]]
      if (is.factor(col) || is.character(col)) {
        if (is_train) {
          lvls <- if (is.factor(col)) levels(col) else sort(unique(col[!is.na(col)]))
          factor_levels[[cname]] <- lvls
        } else {
          lvls <- if (!is.null(factor_levels)) factor_levels[[cname]] else NULL
          if (is.null(lvls)) {
            lvls <- if (is.factor(col)) levels(col) else sort(unique(col[!is.na(col)]))
          }
        }
        num_cols[[j]] <- as.double(match(as.character(col), lvls))
        cat_indices <- c(cat_indices, j - 1L)
      } else if (!is.null(factor_levels) && !is.null(factor_levels[[cname]])) {
        lvls <- factor_levels[[cname]]
        num_cols[[j]] <- as.double(match(as.character(col), lvls))
        cat_indices <- c(cat_indices, j - 1L)
      } else {
        num_cols[[j]] <- as.double(col)
      }
    }
    flat_data <- if (cols > 0L) unlist(num_cols, use.names = FALSE) else numeric(0)
    return(list(
      flat_data = flat_data,
      rows = as.integer(rows),
      cols = as.integer(cols),
      factor_levels = factor_levels,
      cat_indices = as.integer(cat_indices),
      col_names = col_names
    ))
  }

  if (!is.matrix(x)) {
    x <- as.matrix(x)
  }
  storage.mode(x) <- "double"
  list(
    flat_data = as.vector(x),
    rows = as.integer(nrow(x)),
    cols = as.integer(ncol(x)),
    factor_levels = factor_levels,
    cat_indices = integer(0),
    col_names = colnames(x)
  )
}

.is_classification_objective <- function(objective) {
  !is.null(objective) && objective %in% c("LogLoss", "BrierLoss", "HingeLoss")
}

#' Train a PerpetualBooster model
#'
#' Perpetual is a self-generalizing gradient boosting machine that doesn't need 
#' hyperparameter optimization. It automatically finds the best configuration 
#' based on the provided budget.
#'
#' @param x A matrix or data.frame of features.
#' @param y A vector of targets (numeric for regression, factor/integer for classification).
#' @param objective A string specifying the objective function. Default is "LogLoss".
#' @param budget A numeric value ensuring the training time does not exceed this budget (in normalized units).
#' @param iteration_limit An integer limit on the number of iterations.
#' @param stopping_rounds An integer for early stopping.
#' @param max_bin Integer, max number of bins for histograms.
#' @param num_threads Integer, number of threads to use.
#' @param missing Value to consider as missing data. Default is NaN.
#' @param allow_missing_splits Boolean.
#' @param create_missing_branch Boolean. Whether to create a separate branch for missing values (ternary trees).
#' @param missing_node_treatment String. How to handle weights for missing nodes if create_missing_branch is True. Options: "None", "AssignToParent", "AverageLeafWeight", "AverageNodeWeight".
#' @param log_iterations Integer.
#' @param quantile Numeric.
#' @param reset Boolean.
#' @param timeout Numeric.
#' @param memory_limit Numeric.
#' @param seed Integer seed for reproducibility.
#' @param calibration_method String specifying the calibration method for prediction intervals. Options: "WeightVariance", "MinMax", "GRP", "Conformal".
#' @param save_node_stats Boolean. Whether to save node statistics (required for some calibration methods and importance types).
#' @param categorical_features Optional integer vector (0-based or 1-based via `categorical_features`) or column names of categorical features. Factor/character columns in a `data.frame` are detected automatically.
#' @param ... Additional arguments.
#'
#' @return A \code{PerpetualBooster} object.
#' @export
perpetual <- function(x, y, objective = "LogLoss", budget = NULL, 
                      iteration_limit = NULL, stopping_rounds = NULL, 
                      max_bin = NULL, num_threads = NULL, missing = NULL,
                      allow_missing_splits = NULL, create_missing_branch = NULL,
                      missing_node_treatment = NULL, log_iterations = NULL,
                      quantile = NULL, reset = NULL, timeout = NULL,
                      memory_limit = NULL, seed = NULL, calibration_method = NULL, 
                      save_node_stats = NULL, categorical_features = NULL, ...) {
  prep <- .prepare_perpetual_features(x, is_train = TRUE)
  flat_data <- prep$flat_data
  rows <- prep$rows
  cols <- prep$cols

  cat_idx <- prep$cat_indices
  if (!is.null(categorical_features)) {
    if (is.character(categorical_features) && !is.null(prep$col_names)) {
      matched <- match(categorical_features, prep$col_names)
      if (any(is.na(matched))) {
        stop("Unknown categorical_features column(s): ",
             paste(categorical_features[is.na(matched)], collapse = ", "))
      }
      user_cats <- as.integer(matched - 1L)
    } else {
      user_cats <- as.integer(categorical_features)
    }
    cat_idx <- unique(c(cat_idx, user_cats))
  }
  cat_arg <- if (length(cat_idx) > 0L) as.integer(cat_idx) else NULL

  is_cls <- .is_classification_objective(objective)
  class_labels <- NULL
  classes <- NULL

  if (is_cls) {
    if (is.factor(y) || is.character(y)) {
      y_fac <- as.factor(y)
      class_labels <- levels(y_fac)
      y_codes <- as.double(as.integer(y_fac) - 1L)
      classes <- seq_along(class_labels) - 1.0
      y_fit <- y_codes
    } else {
      y_num <- as.double(y)
      classes <- sort(unique(y_num[!is.na(y_num)]))
      if (length(classes) == 2L) {
        # Map arbitrary binary numeric labels (e.g. c(0, 1), c(1, 2), c(-1, 1)) to {0.0, 1.0}
        y_fit <- ifelse(is.na(y_num), NA_real_, ifelse(y_num == classes[2L], 1.0, 0.0))
      } else {
        y_fit <- y_num
      }
    }
  } else {
    y_fit <- as.double(y)
  }
  
  # Ensure integer types for optional parameters
  if (!is.null(iteration_limit)) iteration_limit <- as.integer(iteration_limit)
  if (!is.null(stopping_rounds)) stopping_rounds <- as.integer(stopping_rounds)
  if (!is.null(max_bin)) max_bin <- as.integer(max_bin)
  if (!is.null(num_threads)) num_threads <- as.integer(num_threads)
  if (!is.null(log_iterations)) log_iterations <- as.integer(log_iterations)
  if (!is.null(seed)) seed <- as.integer(seed)
  if (!is.null(save_node_stats)) save_node_stats <- as.logical(save_node_stats)
  
  ptr <- .Call("PerpetualBooster_new",
        objective,
        budget,
        max_bin,
        num_threads,
        missing,
        allow_missing_splits,
        create_missing_branch,
        missing_node_treatment,
        log_iterations,
        quantile,
        reset,
        timeout,
        iteration_limit,
        memory_limit,
        stopping_rounds,
        seed,
        calibration_method,
        save_node_stats,
        cat_arg,
        PACKAGE = "perpetual"
  )
  
  # Create a lightweight R6-like object (just a list with class)
  model <- structure(list(.ptr = ptr), class = "PerpetualBooster")
  
  # Fit
  .Call("PerpetualBooster_fit", ptr, flat_data, rows, cols, y_fit, classes, PACKAGE = "perpetual")
  
  # Store classes, factor encodings, and objective
  if (!is.null(classes) && length(classes) > 0L) {
    attr(model, "classes") <- classes
  }
  if (!is.null(class_labels)) {
    attr(model, "class_labels") <- class_labels
  }
  if (length(prep$factor_levels) > 0L) {
    attr(model, "factor_levels") <- prep$factor_levels
  }
  attr(model, "objective") <- objective
  
  return(model)
}

#' Predict using a PerpetualBooster model
#'
#' @param object A \code{PerpetualBooster} object.
#' @param newdata A matrix or data.frame of new data to predict on.
#' @param type Type of prediction: "class", "prob", "raw", "contribution", or "interval". Defaults to "class" for classification models and "raw" for regression/ranking models.
#' @param method Method for prediction contributions. Default "average".
#' @param ... Additional arguments.
#'
#' @return A vector or matrix of predictions.
#' @export
predict.PerpetualBooster <- function(object, newdata, type = NULL, method = "average", ...) {
  classes <- attr(object, "classes")
  class_labels <- attr(object, "class_labels")
  objective <- attr(object, "objective")
  has_classes <- !is.null(classes) && length(classes) > 0L

  if (is.null(type)) {
    type <- if (has_classes) "class" else "raw"
  } else {
    type <- match.arg(type, c("class", "prob", "raw", "contribution", "interval"))
  }
  
  prep <- .prepare_perpetual_features(
    newdata,
    factor_levels = attr(object, "factor_levels"),
    is_train = FALSE
  )
  flat_data <- prep$flat_data
  rows <- prep$rows
  cols <- prep$cols

  if (type == "contribution") {
    contribs <- .Call("PerpetualBooster_predict_contributions", object$.ptr, flat_data, rows, cols, method, PACKAGE = "perpetual")
    if (has_classes && length(classes) > 2L) {
      n_classes <- length(classes)
      return(matrix(contribs, nrow = rows, ncol = (cols + 1L) * n_classes, byrow = TRUE))
    }
    contrib_mat <- matrix(contribs, nrow = rows, ncol = cols + 1L, byrow = TRUE)
    return(contrib_mat)
  }

  if (type == "interval") {
    intervals <- .Call("PerpetualBooster_predict_intervals", object$.ptr, flat_data, rows, cols, PACKAGE = "perpetual")
    return(intervals)
  }

  if (has_classes && length(classes) > 2L && type == "prob") {
    n_classes <- length(classes)
    probs_flat <- .Call("PerpetualBooster_predict_proba", object$.ptr, flat_data, rows, cols, PACKAGE = "perpetual")
    probs <- matrix(probs_flat, nrow = rows, ncol = n_classes, byrow = TRUE)
    if (!is.null(class_labels) && length(class_labels) == n_classes) {
      colnames(probs) <- class_labels
    }
    return(probs)
  }

  raw_preds <- .Call("PerpetualBooster_predict", object$.ptr, flat_data, rows, cols, PACKAGE = "perpetual")

  if (type == "raw") {
    return(raw_preds)
  }

  if (!has_classes) {
    if (type == "prob") {
      return(1 / (1 + exp(-raw_preds)))
    }
    return(raw_preds)
  }

  if (length(classes) <= 2L) {
    if (length(classes) == 2L && .is_classification_objective(objective)) {
      if (identical(objective, "HingeLoss")) {
        probs <- 1 / (1 + exp(-raw_preds))
        if (type == "prob") {
          return(probs)
        }
        idx <- ifelse(raw_preds >= 0.0, 2L, 1L)
      } else {
        probs <- .Call("PerpetualBooster_predict_proba", object$.ptr, flat_data, rows, cols, PACKAGE = "perpetual")
        if (type == "prob") {
          return(probs)
        }
        idx <- ifelse(probs >= 0.5, 2L, 1L)
      }
      if (!is.null(class_labels) && length(class_labels) == 2L) {
        return(class_labels[idx])
      }
      return(classes[idx])
    }
    return(raw_preds)
  } else {
    n_classes <- length(classes)
    preds_mat <- matrix(raw_preds, nrow = rows, ncol = n_classes, byrow = FALSE)
    max_idx <- max.col(preds_mat, ties.method = "first")
    if (!is.null(class_labels) && length(class_labels) == n_classes) {
      return(class_labels[max_idx])
    }
    return(classes[max_idx])
  }
}

#' Print PerpetualBooster
#'
#' @param x A \code{PerpetualBooster} object.
#' @param ... Additional arguments.
#'
#' @export
print.PerpetualBooster <- function(x, ...) {
  n_trees <- .Call("PerpetualBooster_number_of_trees", x$.ptr, PACKAGE = "perpetual")
  base_score <- .Call("PerpetualBooster_base_score", x$.ptr, PACKAGE = "perpetual")

  cat("Perpetual Boosting Machine model\n")
  cat("Number of trees: ", n_trees, "\n")
  cat("Base score: ", base_score, "\n")
  classes <- attr(x, "classes")
  if (!is.null(classes) && length(classes) > 0) {
    cat("Classes: ", paste(classes, collapse = ", "), "\n")
  }
  invisible(x)
}

#' Save a PerpetualBooster model
#'
#' @param model A \code{PerpetualBooster} object.
#' @param path String, path to save the model.
#'
#' @export
perpetual_save <- function(model, path) {
  if (!inherits(model, "PerpetualBooster")) {
    stop("model must be a PerpetualBooster object")
  }
  .Call("PerpetualBooster_save_booster", model$.ptr, path, PACKAGE = "perpetual")
}

#' Load a PerpetualBooster model
#'
#' @param path String, path to the saved model.
#'
#' @return A \code{PerpetualBooster} object.
#' @export
perpetual_load <- function(path) {
  if (!file.exists(path)) {
    stop("File not found: ", path)
  }
  
  ptr <- .Call("PerpetualBooster_load_booster", path, PACKAGE = "perpetual")
  model <- structure(list(.ptr = ptr), class = "PerpetualBooster")
  
  classes <- .Call("PerpetualBooster_get_classes", model$.ptr, PACKAGE = "perpetual")
  if (length(classes) > 0) {
    attr(model, "classes") <- classes
  }
  
  objective <- .Call("PerpetualBooster_get_objective", model$.ptr, PACKAGE = "perpetual")
  if (!is.null(objective) && nzchar(objective)) {
    attr(model, "objective") <- objective
  }
  
  return(model)
}

#' Calibrate a PerpetualBooster model
#'
#' @param model A \code{PerpetualBooster} object.
#' @param x Validation features.
#' @param y Validation targets.
#' @param x_cal Calibration features.
#' @param y_cal Calibration targets.
#' @param alpha Calibration parameter.
#' @param method String specifying the calibration method to use. If NULL, uses the method configured in the model.
#'
#' @export
perpetual_calibrate <- function(model, x, y, x_cal, y_cal, alpha, method = NULL) {
  factor_levels <- attr(model, "factor_levels")
  prep_x <- .prepare_perpetual_features(x, factor_levels = factor_levels, is_train = FALSE)
  prep_cal <- .prepare_perpetual_features(x_cal, factor_levels = factor_levels, is_train = FALSE)
  
  .Call("PerpetualBooster_calibrate", model$.ptr, 
        prep_x$flat_data, prep_x$rows, prep_x$cols, as.double(y),
        prep_cal$flat_data, prep_cal$rows, prep_cal$cols, as.double(y_cal),
        as.double(alpha), method, PACKAGE = "perpetual")
  invisible(model)
}

#' Get feature importance
#'
#' @param model A \code{PerpetualBooster} object.
#' @param method String, method for importance (e.g. "gain").
#' @param normalize Boolean.
#'
#' @return A named vector of importances.
#' @export
perpetual_importance <- function(model, method = "gain", normalize = TRUE) {
  imp <- .Call("PerpetualBooster_calculate_feature_importance", model$.ptr, method, normalize, PACKAGE = "perpetual")
  # imp is a list (from Rust) but with names. Wait, in Rust we returned a Named Vector!
  # So imp is a named numeric vector
  return(imp)
}

#' Get the number of trees in the model
#'
#' @param model A \code{PerpetualBooster} object.
#' @return Integer, number of trees.
#' @export
perpetual_n_trees <- function(model) {
  .Call("PerpetualBooster_number_of_trees", model$.ptr, PACKAGE = "perpetual")
}

#' Get the base score of the model
#'
#' @param model A \code{PerpetualBooster} object.
#' @return Numeric, base score.
#' @export
perpetual_base_score <- function(model) {
  .Call("PerpetualBooster_base_score", model$.ptr, PACKAGE = "perpetual")
}

#' Dump model to JSON string
#'
#' @param model A \code{PerpetualBooster} object.
#' @return String, JSON representation of the model.
#' @export
perpetual_to_json <- function(model) {
  .Call("PerpetualBooster_json_dump", model$.ptr, PACKAGE = "perpetual")
}

#' PerpetualBooster
#'
#' PerpetualBooster object for creating and loading models.
#'
#' @export
PerpetualBooster <- list(
    new = function(...) {
        perpetual(...)
    },
    load_booster = function(path) {
        perpetual_load(path)
    }
)
