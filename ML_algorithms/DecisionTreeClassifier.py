import numpy as np
import pandas as pd


class Node() :
    def __init__(self, feature_index = None, threshold = None, left = None, right = None, info_gain = None, value = None) :
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.info_gain = info_gain

        self.value = value

class DecisionTreeClassifier() :
    def __init__(self, max_depth = None , min_samples_split = 2) :
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def build_tree(self, dataset, curr_depth = 0) :
        X, Y = dataset[:,:-1], dataset[:,-1]
        num_samples, num_features = np.shape(X)

        if num_samples >= self.min_samples_split and (self.max_depth is None or curr_depth < self.max_depth) :
            best_split = self.get_best_split(dataset, num_samples, num_features)
            if best_split["info_gain"] > 0 :
                left_subtree = self.build_tree(best_split["dataset_left"], curr_depth + 1)
                right_subtree = self.build_tree(best_split["dataset_right"], curr_depth + 1)
                return Node(best_split["feature_index"], best_split["threshold"], left_subtree, right_subtree, best_split["info_gain"])

        leaf_value = self.calculate_leaf_value(Y)
        return Node(value = leaf_value)
    
    def get_best_split(self, dataset, num_samples, num_features) :
        best_split = {}
        max_info_gain = -float("inf")

        for feature_index in range(num_features) :
            feature_values = dataset[:, feature_index]
            possible_thresholds = np.unique(feature_values)

            for threshold in possible_thresholds :
                dataset_left, dataset_right = self.split(dataset, feature_index, threshold)

                if len(dataset_left) > 0 and len(dataset_right) > 0 :
                    y, left_y, right_y = dataset[:,-1], dataset_left[:,-1], dataset_right[:,-1]
                    curr_info_gain = self.information_gain(y, left_y, right_y)

                    if curr_info_gain > max_info_gain :
                        best_split["feature_index"] = feature_index
                        best_split["threshold"] = threshold
                        best_split["dataset_left"] = dataset_left
                        best_split["dataset_right"] = dataset_right
                        best_split["info_gain"] = curr_info_gain
                        max_info_gain = curr_info_gain

        return best_split
    
    def split(self, dataset, feature_index, threshold) :
        dataset_left = np.array([row for row in dataset if row[feature_index] <= threshold])
        dataset_right = np.array([row for row in dataset if row[feature_index] > threshold])
        return dataset_left, dataset_right
    
    def information_gain(self, parent, left_child, right_child) :
        weight_left = len(left_child) / len(parent)
        weight_right = len(right_child) / len(parent)
        gain = self.entropy(parent) - (weight_left * self.entropy(left_child) + weight_right * self.entropy(right_child))
        return gain
    
    def entropy(self, y) :
        class_labels, counts = np.unique(y, return_counts = True)
        entropy = 0
        for i in range(len(class_labels)) :
            probability = counts[i] / len(y)
            entropy -= probability * np.log2(probability)

        return entropy
    
    def calculate_leaf_value(self, Y) :
        class_labels, counts = np.unique(Y, return_counts = True)
        leaf_value = class_labels[np.argmax(counts)]
        return leaf_value
    
    def fit(self, X, Y) :
        dataset = np.concatenate((X, Y.reshape(-1,1)), axis = 1)
        self.tree = self.build_tree(dataset)

    def predict(self, X) :
        preditions = [self.make_prediction(x, self.tree) for x in X]
        return np.array(preditions)
    
    def make_prediction(self, x, tree) :
        if tree.value is not None :
            return tree.value

        feature_value = x[tree.feature_index]

        if feature_value <= tree.threshold :
            return self.make_prediction(x, tree.left)
        else :
            return self.make_prediction(x, tree.right)