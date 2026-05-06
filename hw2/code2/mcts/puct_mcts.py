from .node import MCTSNode, INF
from .config import MCTSConfig
from env.base_env import BaseGame

from model.linear_model_trainer import NumpyLinearModelTrainer
import numpy as np


class PUCTMCTS:
    def __init__(self, init_env:BaseGame, model: NumpyLinearModelTrainer, config: MCTSConfig, root:MCTSNode=None):
        self.model = model
        self.config = config
        self.root = root
        if root is None:
            self.init_tree(init_env)
        self.root.cut_parent()
    
    def init_tree(self, init_env:BaseGame):
        env = init_env.fork()
        obs = env.observation
        self.root = MCTSNode(
            action=None, env=env, reward=0
        )
        # compute and save predicted policy
        child_prior, _ = self.model.predict(env.compute_canonical_form_obs(obs, env.current_player))
        self.root.set_prior(child_prior)
    
    def get_subtree(self, action:int):
        # return a subtree with root as the child of the current root
        # the subtree represents the state after taking action
        if self.root.has_child(action):
            new_root = self.root.get_child(action)
            return PUCTMCTS(new_root.env, self.model, self.config, new_root)
        else:
            return None
    
    def puct_action_select(self, node:MCTSNode):
       # select the best action based on PUCB when expanding the tree
        
        ########################
        # TODO: your code here #
        ########################
        valid_mask = node.action_mask.astype(bool)
        if np.sum(valid_mask) <= 0:
            return int(np.argmax(node.action_mask))

        priors = node.child_priors.astype(np.float64).copy()
        priors *= valid_mask
        if np.sum(priors) <= 0:
            priors = valid_mask.astype(np.float64)
        priors /= np.sum(priors)

        total_visit = np.sum(node.child_N_visit)
        if self.config.with_noise and node.parent is None and total_visit == 0:
            noise = np.zeros_like(priors)
            alpha = [self.config.dir_alpha] * int(np.sum(valid_mask))
            noise[valid_mask] = np.random.dirichlet(alpha)
            priors = (1 - self.config.dir_epsilon) * priors + self.config.dir_epsilon * noise

        q_value = np.zeros(node.n_action, dtype=np.float64)
        visited = node.child_N_visit > 0
        q_value[visited] = node.child_V_total[visited] / node.child_N_visit[visited]

        u_value = self.config.C * priors * np.sqrt(total_visit + 1.0) / (1 + node.child_N_visit)

        score = q_value + u_value
        score[~valid_mask] = -INF
        return int(np.argmax(score))
        ########################

    def backup(self, node:MCTSNode, value):
        # backup the value of the leaf node to the root
        # update N_visit and V_total of each node in the path
        
        ########################
        # TODO: your code here #
        ########################
        current = node
        current_value = value
        while current.parent is not None:
            parent = current.parent
            action = current.action
            parent.child_N_visit[action] += 1
            parent.child_V_total[action] += current_value

            current = parent
            current_value = -current_value
        ########################  
    
    def pick_leaf(self):
        # select the leaf node to expand
        # the leaf node is the node that has not been expanded
        # create and return a new node if game is not ended
        
        ########################
        # TODO: your code here #
        ########################
        node = self.root
        while True:
            if node.done:
                return node
            action = self.puct_action_select(node)
            if node.has_child(action):
                node = node.get_child(action)
            else:
                return node.add_child(action)
        ########################
    
    def get_policy(self, node:MCTSNode = None):
        # return the policy of the tree(root) after the search
        # the policy conmes from the visit count of each action 
        
        ########################
        # TODO: your code here #
        ########################
        if node is None:
            node = self.root

        valid_mask = node.action_mask.astype(bool)
        if np.sum(valid_mask) <= 0:
            return np.ones(node.n_action, dtype=np.float64) / node.n_action

        visits = node.child_N_visit.astype(np.float64)
        visits *= valid_mask

        if self.config.temperature <= 1e-8:
            policy = np.zeros_like(visits)
            best_action = int(np.argmax(visits))
            if visits[best_action] <= 0:
                best_action = int(np.argmax(node.action_mask))
            policy[best_action] = 1.0
            return policy

        visits = np.power(visits, 1.0 / self.config.temperature)
        if np.sum(visits) <= 0:
            policy = valid_mask.astype(np.float64)
            return policy / np.sum(policy)

        return visits / np.sum(visits)
        ########################

    def search(self):
        for _ in range(self.config.n_search):
            leaf = self.pick_leaf()
            value = 0
            if leaf.done:
                ########################
                # TODO: your code here #
                ########################
                # leaf.reward is from the parent player's perspective.
                value = leaf.reward
                ########################
            else:
                ########################
                # TODO: your code here #
                ########################
                # NOTE: you should compute the policy and value 
                #       using the value&policy model!
                canonical_obs = leaf.env.get_canonical_form_obs()
                child_prior, leaf_value = self.model.predict(canonical_obs)
                leaf.set_prior(child_prior)

                # model value is from the leaf current player's perspective;
                # convert to parent perspective before backup.
                value = -float(np.asarray(leaf_value).reshape(-1)[0])
                ########################
            self.backup(leaf, value)
            
        return self.get_policy(self.root)