#ifndef DISTRIBUTED_OCTTREE_HPP
#define DISTRIBUTED_OCTTREE_HPP

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <algorithm>

#include <vector>
#include <utility>
#include <array>
#include <bitset>
#include <boost/container/flat_set.hpp>
#include <mpi.h>
#include <spatial_ds/OctTree/OctTree.hpp>
#include "RankedValue.hpp"


#ifdef DEBUG_MODE
#include <iostream>
#endif // DEBUG_MODE

#define MAX_DIRECTIONS_SIZE (MAX_DEPTH + 1)

#define MAX_RANKS_FOR_LEAF_DEFAULT 4

template<typename T, int max_ranks_per_leaf, int max_directions_size>
using DistributedOctNode = typename OctTree<OctTreeRankedValue<T, max_ranks_per_leaf, max_directions_size>>::OctTreeNode;

template<typename T, int max_ranks_per_leaf = MAX_RANKS_FOR_LEAF_DEFAULT>
class DistributedOctTree
{
public:
    using RankedValue = OctTreeRankedValue<T, max_ranks_per_leaf, MAX_DIRECTIONS_SIZE>;
    using DistributedOctTreeNode = DistributedOctNode<T, max_ranks_per_leaf, MAX_DIRECTIONS_SIZE>;

public:
    DistributedOctTree(const OctTree<T> *tree, bool detailedNodeInfo = false, const MPI_Comm &comm = MPI_COMM_WORLD, int flatRoutingMode = 0);

    // Direct-partition constructor: builds the exact same DistributedOctTree directly from local points without
    // allocating a full local OctTree<T> when detailedNodeInfo is false.
    DistributedOctTree(const T &ll, const T &ur, const std::vector<T> &points, bool detailedNodeInfo = false, const MPI_Comm &comm = MPI_COMM_WORLD, int flatRoutingMode = 1);

    ~DistributedOctTree(){delete this->octTree;};

    inline void SetFlatRoutingMode(int Mode)
    {
        if(Mode < 0 || Mode > 2)
        {
            throw std::invalid_argument("DistributedOctTree::SetFlatRoutingMode: mode must be 0, 1, or 2");
        }
        if(Mode == this->flatRoutingMode_)
        {
            return;
        }
        this->flatRoutingMode_ = Mode;
        this->ownerLeavesBuilt = false;
        this->ownerLeaves.clear();
        this->ownerLeafBoxesData_.clear();
        this->ownerLeafBoxesOffsets_.clear();
        this->indexedLeafCount = 0;
        if(Mode != 0 && this->octTree != nullptr && this->flatNodes_.empty())
        {
            this->buildFlatMirror();
        }
    }

    inline int GetFlatRoutingMode() const{return this->flatRoutingMode_;};

    #ifdef DEBUG_MODE
    void print() const{this->octTree->print();};
    #endif // DEBUG_MODE

    boost::container::flat_set<int> getIntersectingRanks(const Sphere<T> &sphere) const;
    
    inline boost::container::flat_set<int> getIntersectingRanks(const T &center, const typename T::coord_type radius) const{return this->getIntersectingRanks(Sphere<T>(center, radius));};
    
    int getDepth() const{return this->octTree->getDepth();};
    
    OctTree<RankedValue> *getOctTree(){return this->octTree;};

    const OctTree<RankedValue> *getOctTree() const{return this->octTree;};

    std::vector<T> getRankValues(int _rank) const;

    inline std::vector<T> getMyValues() const{return this->getRankValues(this->rank);};

    std::vector<BoundingBox<T>> getRankBoundingBoxes(int _rank) const;

    std::vector<BoundingBox<T>> getRankBoundingBoxesUnique(int _rank) const;

    inline std::vector<BoundingBox<T>> getMyBoundingBoxes() const{return this->getRankBoundingBoxes(this->rank);};

    inline std::vector<BoundingBox<T>> getMyBoundingBoxesUnique() const{return this->getRankBoundingBoxesUnique(this->rank);};

    std::vector<std::vector<BoundingBox<T>>> getBoundingBoxesOfRanks(void) const;

    std::vector<BoundingBox<T>> getBigBoundingBoxesOfRanks(void) const;

    std::vector<std::vector<direction_t>> getRankDirections(int _rank) const;

    template<typename U>
    std::vector<rank_t> GetRanksOfPoint(const U &point) const;

    inline std::vector<const DistributedOctTreeNode*> getRankNodes(int _rank) const
    {
        return this->getValuesIf([](const DistributedOctTreeNode *node){return node->value.owners.empty();}, 
                            [&_rank](const DistributedOctTreeNode *node){return std::find(node->value.owners.cbegin(), node->value.owners.cend(), _rank) != node->value.owners.cend();});
    }

    inline std::vector<std::vector<direction_t>> getMyDirections() const{return this->getRankDirections(this->rank);};

    inline std::vector<const DistributedOctTreeNode*> getMyNodes() const{return this->getRankNodes(this->rank);};

    template<typename U>
    std::vector<std::pair<typename T::coord_type, typename T::coord_type>> getClosestFurthestPointsByRanks(const U &point) const;

    // Restricted form of getClosestFurthestPointsByRanks: entry `owner` of that vector, bit for bit, evaluated over
    // the leaves that carry `owner` only. Minimum and maximum over the same leaves do not depend on the order, and
    // both functions evaluate a leaf with leafDistances. The per-owner leaf index is built at the first call (or by
    // buildOwnerLeafIndex) and kept for the life of this tree, which never changes after construction; no MPI.
    template<typename U>
    std::pair<typename T::coord_type, typename T::coord_type> getClosestFurthestPointOfRank(const U &point, int owner, size_t &leavesEvaluated) const;

    inline bool hasOwnerLeafIndex() const{return this->ownerLeavesBuilt;};

    void buildOwnerLeafIndex() const;

    // Leaves visited by getClosestFurthestPointsByRanks (valid after buildOwnerLeafIndex).
    inline size_t getIndexedLeafCount() const{return this->indexedLeafCount;};

    #ifdef DEBUG_MODE
    inline bool validate() const{if(this->octTree != nullptr) return this->validateHelper(this->octTree->getRoot()); return true;};
    #endif // DEBUG_MODE

    std::vector<const DistributedOctTreeNode*> getValuesIf(const std::function<bool(const DistributedOctTreeNode*)> &ifOpenFunction, const std::function<bool(const DistributedOctTreeNode*)> &ifAddValueFunction) const;

private:
    OctTree<RankedValue> *octTree = nullptr;
    MPI_Comm comm;
    int rank, size;
    bool detailedNodeInfo; // whether or not to save detailed info on the leaf nodes
    size_t treeSize;
    int flatRoutingMode_ = 0;

    // Flat L2-resident mirror for getIntersectingRanks and getClosestFurthestPointsByRanks (modes 1 and 2).
    // Built once at construction (or on SetFlatRoutingMode) in BFS order so each node's non-null children are
    // contiguous at [firstChild, firstChild + childCount).
    struct FlatNode
    {
        typename T::coord_type ll[3];
        typename T::coord_type ur[3];
        std::int32_t firstChild;
        std::uint8_t childCount;
        std::uint8_t isLeaf;
    };

    struct FlatLeafBox
    {
        typename T::coord_type ll[3];
        typename T::coord_type ur[3];
    };

    struct FlatLeafEntry
    {
        FlatLeafBox box;
        std::uint32_t ownerBegin;
        std::uint32_t ownerCount;
    };

    std::vector<FlatNode> flatNodes_;
    std::vector<std::uint64_t> flatSubtreeMasks_;
    size_t flatMaskWords_ = 0;
    std::vector<FlatLeafEntry> flatLeaves_;
    std::vector<int> flatLeafOwners_;

    // Per-owner leaf index of getClosestFurthestPointOfRank: ownerLeaves[r] lists the leaves whose owners include r,
    // in the order getClosestFurthestPointsByRanks visits them. Built lazily, at most once.
    mutable std::vector<std::vector<const DistributedOctTreeNode*>> ownerLeaves;
    mutable std::vector<FlatLeafBox> ownerLeafBoxesData_;
    mutable std::vector<size_t> ownerLeafBoxesOffsets_;
    mutable bool ownerLeavesBuilt = false;
    mutable size_t indexedLeafCount = 0;

    // Squared distances from `point` to the closest and furthest points of a leaf's box. Never inlined, so the dense
    // and restricted lookups run the same machine code for a leaf and cannot round differently.
    template<typename U>
    static void leafDistances(const DistributedOctTreeNode *node, const U &point, typename T::coord_type &closestDist, typename T::coord_type &furthestDist) __attribute__((noinline));

    template<typename U>
    static void flatLeafDistances(const FlatLeafBox &box, const U &point, typename T::coord_type &closestDist, typename T::coord_type &furthestDist) __attribute__((noinline));

    static inline bool flatSphereBoxIntersection(const typename T::coord_type boxLL[3], const typename T::coord_type boxUR[3], const T &center, typename T::coord_type radiusThreshold)
    {
        typename T::coord_type distance = 0;
        for(int i = 0; i < DIM; i++)
        {
            const typename T::coord_type centerCoord = center[i];
            typename T::coord_type closestPointCoord;
            if(centerCoord < boxLL[i])
            {
                closestPointCoord = boxLL[i];
            }
            else if(centerCoord <= boxUR[i])
            {
                closestPointCoord = centerCoord;
            }
            else
            {
                closestPointCoord = boxUR[i];
            }
            typename T::coord_type delta = closestPointCoord - centerCoord;
            delta *= delta;
            distance += delta;
        }
        return (distance <= radiusThreshold);
    }

    static int cachedBatchedEnvMode();

    void buildTreeHelper(DistributedOctTreeNode *newNode, const typename OctTree<T>::OctTreeNode *node, std::vector<direction_t> &directionsInMyTree);

    // Level-synchronous build without detailed node info: the same tree as buildTreeHelper, with one MPI_Allgather
    // per tree level instead of one per internal node.
    void buildTreeBatched(const OctTree<T> *tree);

    // Level-synchronous direct-partition build from local points without materializing a local OctTree<T>.
    void buildTreeBatchedDirect(const T &ll, const T &ur, const std::vector<T> &points);

    void buildTreeDirect(const T &ll, const T &ur, const std::vector<T> &points);

    void buildFlatMirror();

    boost::container::flat_set<int> getIntersectingRanksReference(const Sphere<T> &sphere) const;

    boost::container::flat_set<int> getIntersectingRanksFlat(const Sphere<T> &sphere) const;

    template<typename U>
    std::vector<std::pair<typename T::coord_type, typename T::coord_type>> getClosestFurthestPointsByRanksReference(const U &point) const;

    template<typename U>
    std::vector<std::pair<typename T::coord_type, typename T::coord_type>> getClosestFurthestPointsByRanksFlat(const U &point) const;

    // Structure and owners of two trees agree node by node.
    static bool sameTree(const DistributedOctTreeNode *a, const DistributedOctTreeNode *b);

    void buildTree(const OctTree<T> *tree);

    #ifdef DEBUG_MODE
    bool validateHelper(const DistributedOctTreeNode *node) const;
    #endif // DEBUG_MODE
};

template<typename T, int max_ranks_per_leaf>
DistributedOctTree<T, max_ranks_per_leaf>::DistributedOctTree(const OctTree<T> *tree, bool detailedNodeInfo, const MPI_Comm &comm, int flatRoutingMode)
    : comm(comm), detailedNodeInfo(detailedNodeInfo), flatRoutingMode_(flatRoutingMode)
{
    if(this->flatRoutingMode_ < 0 || this->flatRoutingMode_ > 2)
    {
        throw std::invalid_argument("DistributedOctTree: flatRoutingMode must be 0, 1, or 2");
    }
    MPI_Comm_rank(this->comm, &this->rank);
    MPI_Comm_size(this->comm, &this->size);
    this->buildTree(tree);
    if(this->flatRoutingMode_ != 0 && this->octTree != nullptr)
    {
        this->buildFlatMirror();
    }
}

template<typename T, int max_ranks_per_leaf>
DistributedOctTree<T, max_ranks_per_leaf>::DistributedOctTree(const T &ll, const T &ur, const std::vector<T> &points, bool detailedNodeInfo, const MPI_Comm &comm, int flatRoutingMode)
    : comm(comm), detailedNodeInfo(detailedNodeInfo), flatRoutingMode_(flatRoutingMode)
{
    if(this->flatRoutingMode_ < 0 || this->flatRoutingMode_ > 2)
    {
        throw std::invalid_argument("DistributedOctTree: flatRoutingMode must be 0, 1, or 2");
    }
    MPI_Comm_rank(this->comm, &this->rank);
    MPI_Comm_size(this->comm, &this->size);
    this->buildTreeDirect(ll, ur, points);
    if(this->flatRoutingMode_ != 0 && this->octTree != nullptr)
    {
        this->buildFlatMirror();
    }
}

template<typename T, int max_ranks_per_leaf>
int DistributedOctTree<T, max_ranks_per_leaf>::cachedBatchedEnvMode()
{
    static const int CachedMode = []() -> int {
        const char *const value = std::getenv("RICH_DISTRIBUTED_OCTTREE_BATCHED");
        if(value == nullptr || value[0] == '\0')
        {
            return 1;
        }
        if(value[0] >= '0' && value[0] <= '2' && value[1] == '\0')
        {
            return value[0] - '0';
        }
        return -1;
    }();
    return CachedMode;
}

template<typename T, int max_ranks_per_leaf>
void DistributedOctTree<T, max_ranks_per_leaf>::buildTreeHelper(DistributedOctTreeNode *newNode, const typename OctTree<T>::OctTreeNode *node, std::vector<direction_t> &directionsInMyTree)
{
    assert(newNode != nullptr);
    unsigned char valueToSend = 0; // assumes `CHILDREN` is 8. this variable contains 1 in the `i`th bit iff child `i` exists
    if(node != nullptr)
    {
        for(int i = 0; i < CHILDREN; i++)
        {
            bool bit = (node->children[i] != nullptr || (node->isLeaf and newNode->getChildNumberContaining(node->value) == i));
            valueToSend |= (bit << i);
        }
    }

    std::vector<unsigned char> childBuff(this->size);
    MPI_Allgather(&valueToSend, 1, MPI_UNSIGNED_CHAR, &childBuff[0], 1, MPI_BYTE, this->comm);

    for(int i = 0; i < CHILDREN; i++)
    {
        bool recursiveBuild = false;
        int containingValue = UNDEFINED_OWNER; // who has the `i`th child
        std::vector<int> ranks_containing_child;

        for(int _rank = 0; _rank < this->size; _rank++)
        {
            if(((childBuff[_rank] >> i) & 0x1) == 1)
            {
                ranks_containing_child.push_back(_rank);

                if(containingValue == UNDEFINED_OWNER)
                {
                    // first rank to announce it holds the value
                    containingValue = _rank;
                }
                else
                {
                    // more than one child has a point in this route of the tree, so we continue to split recursively
                    recursiveBuild = true;
                }
            }
        }
        // if somebody holds the value
        if(containingValue != UNDEFINED_OWNER)
        {
            // someone holds the `i`th child
            this->treeSize++;
            newNode->createChild(i); // creates the child in my own tree
            if(recursiveBuild and (ranks_containing_child.size() > max_ranks_per_leaf))
            {
                // there are several holders, call recursive build (until we reach one holder)
                // determine what's the next node in my own tree to continue the recursive build with
                // this node might be null, if I don't have any nodes this depth in the tree
                const typename OctTree<T>::OctTreeNode *nextNode = nullptr;

                bool advancedNode = false; // if went down to a child of current node
                if(node != nullptr)
                {
                    if(node->isLeaf)
                    {
                        nextNode = newNode->children[i]->boundingBox.contains(node->value)? node : nullptr;
                    }
                    else
                    {
                        advancedNode = true;
                        directionsInMyTree.push_back(i);
                        nextNode = node->children[i];
                    }
                }
                else
                {
                    nextNode = nullptr;
                }
                // continue recursively
                this->buildTreeHelper(newNode->children[i], nextNode, directionsInMyTree);
                if(advancedNode)
                {
                    directionsInMyTree.pop_back();
                }
                // several owners
                newNode->children[i]->value.owners.resize(0);
                newNode->children[i]->isLeaf = false;
            }
            else
            {
                if((ranks_containing_child.size() == 1) or (this->detailedNodeInfo))
                {
                    // there is only one holder, set its owner field
                    if(this->detailedNodeInfo)
                    {
                        if(this->rank == containingValue)
                        {
                            const typename OctTree<T>::OctTreeNode *childNode;
                            if(node->isLeaf)
                            {
                                childNode = node;
                            }
                            else
                            {
                                childNode = node->children[i];
                                directionsInMyTree.push_back(i);
                            }
            
                            // copy value, and directions
                            std::memcpy(&newNode->children[i]->value.value, &childNode->value, sizeof(T));
                            std::memcpy(newNode->children[i]->value.directions, directionsInMyTree.data(), sizeof(direction_t) * directionsInMyTree.size());
                            newNode->children[i]->value.directions[directionsInMyTree.size()] = PATH_END_DIRECTION;

                            if(!node->isLeaf)
                            {
                                directionsInMyTree.pop_back();
                            }
                        }
                        MPI_Bcast(&newNode->children[i]->value.value, sizeof(T), MPI_BYTE, containingValue, this->comm);
                        MPI_Bcast(newNode->children[i]->value.directions, sizeof(direction_t) * MAX_DIRECTIONS_SIZE, MPI_BYTE, containingValue, this->comm);
                    }

                    newNode->children[i]->value.owners = {containingValue};
                }
                else
                {
                    // several owners
                    newNode->children[i]->value.owners.resize(ranks_containing_child.size());
                    std::copy(ranks_containing_child.cbegin(), ranks_containing_child.cend(), newNode->children[i]->value.owners.begin());
                }
                newNode->children[i]->isLeaf = true;
            }
        }
        else
        {
            this->treeSize++;
            newNode->children[i] = nullptr;
        }
    }
}

#ifdef DEBUG_MODE
template<typename T, int max_ranks_per_leaf>
bool DistributedOctTree<T, max_ranks_per_leaf>::validateHelper(const DistributedOctTreeNode *node) const
{
    if(node == nullptr)
    {
        return true;
    }
    bool hasChildren = false;
    for(int i = 0; i < CHILDREN; i++)
    {
        if(node->children[i] != nullptr)
        {
            hasChildren = true;
            break;
        }
    }
    if(hasChildren)
    {
        assert(node->isLeaf);
    }
    for(int i = 0; i < CHILDREN; i++)
    {
        assert(this->validateHelper(node->children[i]));
    }
    return true;
}
#endif // DEBUG_MODE

template<typename T, int max_ranks_per_leaf>
void DistributedOctTree<T, max_ranks_per_leaf>::buildTree(const OctTree<T> *tree)
{
    assert(this->octTree == nullptr);
    if(tree == nullptr or tree->getRoot() == nullptr)
    {
        return;
    }
    std::vector<direction_t> directions;
    directions.reserve(MAX_DIRECTIONS_SIZE);
    // tree->print();

    RankedValue ll, ur;

    // RICH_DISTRIBUTED_OCTTREE_BATCHED: 1 (default) builds level by level, 0 recursively (one collective per internal
    // node), 2 builds both and fails unless they agree.  Detailed node info always builds recursively (it broadcasts
    // per leaf).  In mode 0, agreed on this->comm at every construction; in flat-routing modes, the cached process env
    // value avoids an extra MPI_Allreduce on every rebuild.
    int mode = 1;
    if(!this->detailedNodeInfo)
    {
        if(this->flatRoutingMode_ != 0)
        {
            mode = cachedBatchedEnvMode();
            if(mode < 0)
                throw std::invalid_argument("RICH_DISTRIBUTED_OCTTREE_BATCHED must be 0, 1 or 2 on every rank");
        }
        else
        {
            char const* const value = std::getenv("RICH_DISTRIBUTED_OCTTREE_BATCHED");
            if(value != nullptr && value[0] != '\0')
                mode = (value[0] >= '0' && value[0] <= '2' && value[1] == '\0') ? value[0] - '0' : -1;
            int extrema[2] = {mode, -mode};
            MPI_Allreduce(MPI_IN_PLACE, extrema, 2, MPI_INT, MPI_MAX, this->comm);
            if(extrema[0] != -extrema[1] || extrema[0] < 0)
                throw std::invalid_argument("RICH_DISTRIBUTED_OCTTREE_BATCHED must be 0, 1 or 2 on every rank");
            mode = extrema[0];
        }
    }
    else
        mode = 0;

    this->octTree = new OctTree<RankedValue>(tree->getLL(), tree->getUR());
    this->treeSize = 0;
    if(mode == 0)
    {
        this->buildTreeHelper(this->octTree->getRoot(), tree->getRoot(), directions);
        return;
    }
    this->buildTreeBatched(tree);
    if(mode == 2)
    {
        OctTree<RankedValue> *const batched = this->octTree;
        size_t const batchedSize = this->treeSize;
        this->octTree = new OctTree<RankedValue>(tree->getLL(), tree->getUR());
        this->treeSize = 0;
        this->buildTreeHelper(this->octTree->getRoot(), tree->getRoot(), directions);
        bool const same = batchedSize == this->treeSize && sameTree(batched->getRoot(), this->octTree->getRoot());
        delete this->octTree;
        this->octTree = batched;
        if(!same)
            throw std::logic_error("Batched distributed octree differs from the recursive build");
    }
}

template<typename T, int max_ranks_per_leaf>
bool DistributedOctTree<T, max_ranks_per_leaf>::sameTree(const DistributedOctTreeNode *a, const DistributedOctTreeNode *b)
{
    if(a == nullptr || b == nullptr)
        return a == b;
    if(a->isLeaf != b->isLeaf || a->value.owners.size() != b->value.owners.size() ||
       !std::equal(a->value.owners.cbegin(), a->value.owners.cend(), b->value.owners.cbegin()))
        return false;
    for(int i = 0; i < CHILDREN; i++)
        if(!sameTree(a->children[i], b->children[i]))
            return false;
    return true;
}

template<typename T, int max_ranks_per_leaf>
void DistributedOctTree<T, max_ranks_per_leaf>::buildTreeBatched(const OctTree<T> *tree)
{
    // One entry per node still to split, in the same order on every rank (the order the decisions produce): the
    // node in the distributed tree and this rank's matching local node, or nullptr.  Each node is decided exactly
    // as in buildTreeHelper, from the child bits every rank reports for it.
    using LocalNode = typename OctTree<T>::OctTreeNode;
    std::vector<std::pair<DistributedOctTreeNode*, const LocalNode*>> open{{this->octTree->getRoot(), tree->getRoot()}};
    std::vector<std::pair<DistributedOctTreeNode*, const LocalNode*>> next;
    std::vector<unsigned char> mine, gathered;
    std::vector<int> ranks_containing_child;
    while(!open.empty())
    {
        size_t const count = open.size();
        mine.assign(count, 0);
        for(size_t k = 0; k < count; k++)
        {
            DistributedOctTreeNode *const newNode = open[k].first;
            const LocalNode *const node = open[k].second;
            if(node == nullptr)
                continue;
            unsigned char valueToSend = 0;
            for(int i = 0; i < CHILDREN; i++)
            {
                bool bit = (node->children[i] != nullptr || (node->isLeaf and newNode->getChildNumberContaining(node->value) == i));
                valueToSend |= (bit << i);
            }
            mine[k] = valueToSend;
        }
        if(count > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::overflow_error("Distributed octree level too wide for one MPI_Allgather");
        gathered.resize(count * static_cast<size_t>(this->size));
        MPI_Allgather(mine.data(), static_cast<int>(count), MPI_UNSIGNED_CHAR, gathered.data(),
                      static_cast<int>(count), MPI_UNSIGNED_CHAR, this->comm);
        next.clear();
        for(size_t k = 0; k < count; k++)
        {
            DistributedOctTreeNode *const newNode = open[k].first;
            const LocalNode *const node = open[k].second;
            for(int i = 0; i < CHILDREN; i++)
            {
                ranks_containing_child.clear();
                for(int _rank = 0; _rank < this->size; _rank++)
                    if(((gathered[static_cast<size_t>(_rank) * count + k] >> i) & 0x1) == 1)
                        ranks_containing_child.push_back(_rank);
                this->treeSize++;
                if(ranks_containing_child.empty())
                {
                    newNode->children[i] = nullptr;
                    continue;
                }
                newNode->createChild(i);
                if(ranks_containing_child.size() > static_cast<size_t>(max_ranks_per_leaf))
                {
                    // Several holders: split further (the local node may be null, or a leaf outside this child).
                    const LocalNode *nextNode = nullptr;
                    if(node != nullptr)
                        nextNode = node->isLeaf ? (newNode->children[i]->boundingBox.contains(node->value) ? node : nullptr)
                            : node->children[i];
                    next.emplace_back(newNode->children[i], nextNode);
                    newNode->children[i]->value.owners.resize(0);
                    newNode->children[i]->isLeaf = false;
                }
                else
                {
                    newNode->children[i]->value.owners.resize(ranks_containing_child.size());
                    std::copy(ranks_containing_child.cbegin(), ranks_containing_child.cend(),
                              newNode->children[i]->value.owners.begin());
                    newNode->children[i]->isLeaf = true;
                }
            }
        }
        open.swap(next);
    }
}

template<typename T, int max_ranks_per_leaf>
void DistributedOctTree<T, max_ranks_per_leaf>::buildTreeDirect(const T &ll, const T &ur, const std::vector<T> &points)
{
    assert(this->octTree == nullptr);
    const int envMode = this->detailedNodeInfo ? 0 : cachedBatchedEnvMode();
    if(envMode < 0)
    {
        throw std::invalid_argument("RICH_DISTRIBUTED_OCTTREE_BATCHED must be 0, 1 or 2 on every rank");
    }
    if(this->detailedNodeInfo || envMode != 1)
    {
        OctTree<T> localTree(ll, ur, points);
        this->buildTree(&localTree);
        return;
    }

    std::unique_ptr<OctTree<RankedValue>> directGuard(new OctTree<RankedValue>(ll, ur));
    this->octTree = directGuard.get();
    this->treeSize = 0;
    try
    {
        this->buildTreeBatchedDirect(ll, ur, points);

        if(this->flatRoutingMode_ == 2)
        {
            OctTree<T> refLocal(ll, ur, points);
            OctTree<RankedValue> *const directTree = this->octTree;
            const size_t directSize = this->treeSize;
            std::unique_ptr<OctTree<RankedValue>> refGuard(new OctTree<RankedValue>(refLocal.getLL(), refLocal.getUR()));
            this->octTree = refGuard.get();
            this->treeSize = 0;
            try
            {
                this->buildTreeBatched(&refLocal);
            }
            catch(...)
            {
                this->octTree = directTree;
                this->treeSize = directSize;
                throw;
            }
            const bool same = (directSize == this->treeSize) && sameTree(directTree->getRoot(), this->octTree->getRoot());
            this->octTree = directTree;
            this->treeSize = directSize;
            if(!same)
            {
                throw std::runtime_error(
                    "MADVORO_VERIFY_MISMATCH: DistributedOctTree direct-partition build differs from reference OctTree build");
            }
        }
    }
    catch(...)
    {
        this->octTree = nullptr;
        throw;
    }
    directGuard.release();
}

template<typename T, int max_ranks_per_leaf>
void DistributedOctTree<T, max_ranks_per_leaf>::buildTreeBatchedDirect(const T &ll, const T &ur, const std::vector<T> &points)
{
    using Raw_type = typename is_raw_type_defined<T>::type;
    using CoordT = typename T::coord_type;
    using OwnerCountT = typename std::conditional<(max_ranks_per_leaf < 255), std::uint8_t, int>::type;
    static_assert(max_ranks_per_leaf >= 1, "DistributedOctTree requires max_ranks_per_leaf >= 1");

    const BoundingBox<Raw_type> &rootBox = this->octTree->getRoot()->boundingBox;
    for(const T &point : points)
    {
        if(!rootBox.contains(point))
        {
            SpatialDsError eo("OctTree: Value is outside the bounding box of the OctTree");
            eo.addEntry("Point", point);
            eo.addEntry("Bounding box", rootBox);
            throw eo;
        }
    }

    enum class LocalNodeKind : std::uint8_t
    {
        Empty = 0,
        SinglePointLeaf = 1,
        InternalRange = 2
    };

    struct OpenEntry
    {
        DistributedOctTreeNode *distNode;
        LocalNodeKind kind;
        size_t begin; // for InternalRange: start in indices; for SinglePointLeaf: index into points
        size_t end;   // for InternalRange: exclusive end in indices
    };

    const size_t numPoints = points.size();
    std::vector<size_t> indices(numPoints);
    std::iota(indices.begin(), indices.end(), size_t(0));
    std::vector<size_t> scratch(numPoints);

    const T rootCenter = (ll + ur) / 2;
    std::vector<OpenEntry> open;
    open.push_back(OpenEntry{this->octTree->getRoot(), LocalNodeKind::InternalRange, 0, numPoints});
    std::vector<OpenEntry> next;
    std::vector<unsigned char> mine;
    std::vector<unsigned char> gathered;
    std::vector<OwnerCountT> childOwnerCounts;
    std::vector<int> childOwners;
    std::vector<unsigned char> octantsScratch;

    bool atRootLevel = true;
    while(!open.empty())
    {
        const size_t count = open.size();
        mine.assign(count, 0);
        for(size_t k = 0; k < count; ++k)
        {
            const OpenEntry &entry = open[k];
            if(entry.kind == LocalNodeKind::Empty)
            {
                continue;
            }
            if(entry.kind == LocalNodeKind::SinglePointLeaf)
            {
                const int oct = entry.distNode->getChildNumberContaining(points[entry.begin]);
                mine[k] = static_cast<unsigned char>(1u << oct);
                continue;
            }
            if(entry.begin == entry.end)
            {
                continue;
            }
            const CoordT cx = atRootLevel ? rootCenter[0] : entry.distNode->value[0];
            const CoordT cy = atRootLevel ? rootCenter[1] : entry.distNode->value[1];
            const CoordT cz = atRootLevel ? rootCenter[2] : entry.distNode->value[2];
            unsigned char mask = 0;
            for(size_t pos = entry.begin; pos < entry.end; ++pos)
            {
                const T &pt = points[indices[pos]];
                const int oct = ((cx < pt[0]) ? 4 : 0) | ((cy < pt[1]) ? 2 : 0) | ((cz < pt[2]) ? 1 : 0);
                mask = static_cast<unsigned char>(mask | (1u << oct));
                if(mask == 0xFFu)
                {
                    break;
                }
            }
            mine[k] = mask;
        }

        if(count > static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            throw std::overflow_error("Distributed octree level too wide for one MPI_Allgather");
        }
        gathered.resize(count * static_cast<size_t>(this->size));
        MPI_Allgather(mine.data(), static_cast<int>(count), MPI_UNSIGNED_CHAR, gathered.data(),
                      static_cast<int>(count), MPI_UNSIGNED_CHAR, this->comm);

        const size_t totalSlots = count * static_cast<size_t>(CHILDREN);
        childOwnerCounts.assign(totalSlots, static_cast<OwnerCountT>(0));
        childOwners.resize(totalSlots * static_cast<size_t>(max_ranks_per_leaf));

        // Sequential row scan over gathered with 8-byte zero-word skipping; visits ranks in strictly ascending order.
        for(int ownerRank = 0; ownerRank < this->size; ++ownerRank)
        {
            const unsigned char *const row = gathered.data() + static_cast<size_t>(ownerRank) * count;
            size_t k = 0;
            for(; k + 8 <= count; k += 8)
            {
                std::uint64_t word = 0;
                std::memcpy(&word, row + k, sizeof(word));
                if(word == 0)
                {
                    continue;
                }
                for(size_t j = 0; j < 8; ++j)
                {
                    unsigned char bits = row[k + j];
                    if(bits == 0)
                    {
                        continue;
                    }
                    const size_t base = (k + j) * static_cast<size_t>(CHILDREN);
                    while(bits != 0)
                    {
                        const int childIdx = __builtin_ctz(static_cast<unsigned int>(bits));
                        const size_t slot = base + static_cast<size_t>(childIdx);
                        const OwnerCountT n = childOwnerCounts[slot];
                        if(n < static_cast<OwnerCountT>(max_ranks_per_leaf))
                        {
                            childOwners[slot * static_cast<size_t>(max_ranks_per_leaf) + static_cast<size_t>(n)] = ownerRank;
                            childOwnerCounts[slot] = static_cast<OwnerCountT>(n + 1);
                        }
                        else if(n == static_cast<OwnerCountT>(max_ranks_per_leaf))
                        {
                            childOwnerCounts[slot] = static_cast<OwnerCountT>(max_ranks_per_leaf + 1);
                        }
                        bits = static_cast<unsigned char>(bits & (bits - 1));
                    }
                }
            }
            for(; k < count; ++k)
            {
                unsigned char bits = row[k];
                if(bits == 0)
                {
                    continue;
                }
                const size_t base = k * static_cast<size_t>(CHILDREN);
                while(bits != 0)
                {
                    const int childIdx = __builtin_ctz(static_cast<unsigned int>(bits));
                    const size_t slot = base + static_cast<size_t>(childIdx);
                    const OwnerCountT n = childOwnerCounts[slot];
                    if(n < static_cast<OwnerCountT>(max_ranks_per_leaf))
                    {
                        childOwners[slot * static_cast<size_t>(max_ranks_per_leaf) + static_cast<size_t>(n)] = ownerRank;
                        childOwnerCounts[slot] = static_cast<OwnerCountT>(n + 1);
                    }
                    else if(n == static_cast<OwnerCountT>(max_ranks_per_leaf))
                    {
                        childOwnerCounts[slot] = static_cast<OwnerCountT>(max_ranks_per_leaf + 1);
                    }
                    bits = static_cast<unsigned char>(bits & (bits - 1));
                }
            }
        }

        next.clear();
        bool anyInternalNext = false;
        for(size_t k = 0; k < count; ++k)
        {
            const OpenEntry &entry = open[k];
            DistributedOctTreeNode *const newNode = entry.distNode;
            const size_t base = k * static_cast<size_t>(CHILDREN);

            // Partition InternalRange into scratch ONLY for octants that both contain local points and split further.
            unsigned char splitLocalMask = 0;
            if(entry.kind == LocalNodeKind::InternalRange && entry.begin < entry.end)
            {
                for(int i = 0; i < CHILDREN; ++i)
                {
                    if(childOwnerCounts[base + static_cast<size_t>(i)] > static_cast<OwnerCountT>(max_ranks_per_leaf) &&
                       ((mine[k] >> i) & 0x1u) != 0)
                    {
                        splitLocalMask = static_cast<unsigned char>(splitLocalMask | (1u << i));
                    }
                }
            }

            size_t childBegin[CHILDREN] = {0, 0, 0, 0, 0, 0, 0, 0};
            size_t childEnd[CHILDREN] = {0, 0, 0, 0, 0, 0, 0, 0};
            if(splitLocalMask != 0)
            {
                const CoordT cx = atRootLevel ? rootCenter[0] : newNode->value[0];
                const CoordT cy = atRootLevel ? rootCenter[1] : newNode->value[1];
                const CoordT cz = atRootLevel ? rootCenter[2] : newNode->value[2];
                const size_t rangeLen = entry.end - entry.begin;
                octantsScratch.resize(rangeLen);
                size_t counts[CHILDREN] = {0, 0, 0, 0, 0, 0, 0, 0};
                for(size_t off = 0; off < rangeLen; ++off)
                {
                    const T &pt = points[indices[entry.begin + off]];
                    const int oct = ((cx < pt[0]) ? 4 : 0) | ((cy < pt[1]) ? 2 : 0) | ((cz < pt[2]) ? 1 : 0);
                    octantsScratch[off] = static_cast<unsigned char>(oct);
                    if(((splitLocalMask >> oct) & 0x1u) != 0)
                    {
                        ++counts[oct];
                    }
                }
                size_t cursor[CHILDREN] = {0, 0, 0, 0, 0, 0, 0, 0};
                size_t running = entry.begin;
                for(int i = 0; i < CHILDREN; ++i)
                {
                    childBegin[i] = running;
                    cursor[i] = running;
                    running += counts[i];
                    childEnd[i] = running;
                }
                for(size_t off = 0; off < rangeLen; ++off)
                {
                    const unsigned char oct = octantsScratch[off];
                    if(((splitLocalMask >> oct) & 0x1u) != 0)
                    {
                        scratch[cursor[oct]++] = indices[entry.begin + off];
                    }
                }
            }

            for(int i = 0; i < CHILDREN; ++i)
            {
                const size_t slot = base + static_cast<size_t>(i);
                const OwnerCountT ownerCount = childOwnerCounts[slot];
                this->treeSize++;
                if(ownerCount == 0)
                {
                    newNode->children[i] = nullptr;
                    continue;
                }
                newNode->createChild(i);
                DistributedOctTreeNode *const childNode = newNode->children[i];
                if(ownerCount > static_cast<OwnerCountT>(max_ranks_per_leaf))
                {
                    childNode->value.owners.resize(0);
                    childNode->isLeaf = false;
                    if(entry.kind == LocalNodeKind::Empty)
                    {
                        next.push_back(OpenEntry{childNode, LocalNodeKind::Empty, 0, 0});
                    }
                    else if(entry.kind == LocalNodeKind::SinglePointLeaf)
                    {
                        // Matches buildTreeBatched line 443: closed BoundingBox::contains(leaf.value).
                        const bool inside = childNode->boundingBox.contains(points[entry.begin]);
                        next.push_back(inside
                            ? OpenEntry{childNode, LocalNodeKind::SinglePointLeaf, entry.begin, entry.begin}
                            : OpenEntry{childNode, LocalNodeKind::Empty, 0, 0});
                    }
                    else
                    {
                        const size_t cBegin = childBegin[i];
                        const size_t cEnd = childEnd[i];
                        if(cBegin == cEnd)
                        {
                            next.push_back(OpenEntry{childNode, LocalNodeKind::Empty, 0, 0});
                        }
                        else if(cEnd - cBegin == 1)
                        {
                            next.push_back(OpenEntry{childNode, LocalNodeKind::SinglePointLeaf, scratch[cBegin], scratch[cBegin]});
                        }
                        else
                        {
                            const size_t firstPointIdx = scratch[cBegin];
                            const T &firstPoint = points[firstPointIdx];
                            bool allEqual = true;
                            for(size_t pos = cBegin + 1; pos < cEnd; ++pos)
                            {
                                if(!(points[scratch[pos]] == firstPoint))
                                {
                                    allEqual = false;
                                    break;
                                }
                            }
                            if(allEqual)
                            {
                                next.push_back(OpenEntry{childNode, LocalNodeKind::SinglePointLeaf, firstPointIdx, firstPointIdx});
                            }
                            else
                            {
                                anyInternalNext = true;
                                next.push_back(OpenEntry{childNode, LocalNodeKind::InternalRange, cBegin, cEnd});
                            }
                        }
                    }
                }
                else
                {
                    childNode->value.owners.resize(static_cast<size_t>(ownerCount));
                    const int *const ownersSrc = childOwners.data() + slot * static_cast<size_t>(max_ranks_per_leaf);
                    std::copy(ownersSrc, ownersSrc + static_cast<size_t>(ownerCount), childNode->value.owners.begin());
                    childNode->isLeaf = true;
                }
            }
        }
        if(anyInternalNext)
        {
            indices.swap(scratch);
        }
        open.swap(next);
        atRootLevel = false;
    }
}

template<typename T, int max_ranks_per_leaf>
void DistributedOctTree<T, max_ranks_per_leaf>::buildFlatMirror()
{
    this->flatNodes_.clear();
    this->flatSubtreeMasks_.clear();
    this->flatLeaves_.clear();
    this->flatLeafOwners_.clear();
    this->flatMaskWords_ = 0;

    if(this->octTree == nullptr || this->octTree->getRoot() == nullptr || this->size <= 0)
    {
        return;
    }

    const size_t maskWords = (static_cast<size_t>(this->size) + 63u) / 64u;
    this->flatMaskWords_ = maskWords;

    // BFS layout so all non-null children of each node are stored contiguously at [firstChild, firstChild + childCount).
    std::vector<const DistributedOctTreeNode*> bfsNodes;
    bfsNodes.push_back(this->octTree->getRoot());
    this->flatNodes_.emplace_back();

    for(size_t idx = 0; idx < bfsNodes.size(); ++idx)
    {
        const DistributedOctTreeNode *const octNode = bfsNodes[idx];
        const auto &boxLL = octNode->boundingBox.getLL();
        const auto &boxUR = octNode->boundingBox.getUR();

        FlatNode flat{};
        flat.ll[0] = boxLL[0];
        flat.ll[1] = boxLL[1];
        flat.ll[2] = boxLL[2];
        flat.ur[0] = boxUR[0];
        flat.ur[1] = boxUR[1];
        flat.ur[2] = boxUR[2];
        flat.isLeaf = octNode->isLeaf ? static_cast<std::uint8_t>(1) : static_cast<std::uint8_t>(0);
        flat.firstChild = -1;
        flat.childCount = 0;

        if(!octNode->isLeaf)
        {
            const std::int32_t firstChildIdx = static_cast<std::int32_t>(bfsNodes.size());
            std::uint8_t numChildren = 0;
            for(int i = 0; i < CHILDREN; ++i)
            {
                if(octNode->children[i] != nullptr)
                {
                    bfsNodes.push_back(octNode->children[i]);
                    this->flatNodes_.emplace_back();
                    ++numChildren;
                }
            }
            if(numChildren > 0)
            {
                flat.firstChild = firstChildIdx;
                flat.childCount = numChildren;
            }
        }
        this->flatNodes_[idx] = flat;
    }

    const size_t totalNodes = this->flatNodes_.size();
    this->flatSubtreeMasks_.assign(totalNodes * maskWords, std::uint64_t(0));

    // Bottom-up mask aggregation (reverse BFS guarantees every child is processed before its parent).
    for(size_t idx = totalNodes; idx-- > 0;)
    {
        std::uint64_t *const nodeMask = this->flatSubtreeMasks_.data() + idx * maskWords;
        const FlatNode &flat = this->flatNodes_[idx];
        if(flat.isLeaf != 0)
        {
            const DistributedOctTreeNode *const octNode = bfsNodes[idx];
            const std::uint32_t ownerBegin = static_cast<std::uint32_t>(this->flatLeafOwners_.size());
            const size_t numOwners = octNode->value.owners.size();
            for(size_t j = 0; j < numOwners; ++j)
            {
                const int owner = octNode->value.owners[j];
                if(owner >= 0 && owner < this->size)
                {
                    nodeMask[static_cast<size_t>(owner) >> 6] |= (std::uint64_t(1) << (static_cast<unsigned>(owner) & 63u));
                    this->flatLeafOwners_.push_back(owner);
                }
            }
            const std::uint32_t ownerCount = static_cast<std::uint32_t>(this->flatLeafOwners_.size()) - ownerBegin;
            FlatLeafEntry leafEntry{};
            leafEntry.box.ll[0] = flat.ll[0];
            leafEntry.box.ll[1] = flat.ll[1];
            leafEntry.box.ll[2] = flat.ll[2];
            leafEntry.box.ur[0] = flat.ur[0];
            leafEntry.box.ur[1] = flat.ur[1];
            leafEntry.box.ur[2] = flat.ur[2];
            leafEntry.ownerBegin = ownerBegin;
            leafEntry.ownerCount = ownerCount;
            this->flatLeaves_.push_back(leafEntry);
        }
        else if(flat.childCount > 0)
        {
            const size_t firstChild = static_cast<size_t>(flat.firstChild);
            const size_t endChild = firstChild + static_cast<size_t>(flat.childCount);
            for(size_t c = firstChild; c < endChild; ++c)
            {
                const std::uint64_t *const childMask = this->flatSubtreeMasks_.data() + c * maskWords;
                for(size_t w = 0; w < maskWords; ++w)
                {
                    nodeMask[w] |= childMask[w];
                }
            }
        }
    }
}

template<typename T, int max_ranks_per_leaf>
boost::container::flat_set<int> DistributedOctTree<T, max_ranks_per_leaf>::getIntersectingRanksReference(const Sphere<T> &sphere) const
{
    boost::container::flat_set<int> ranks;
    for(const RankedValue &point : this->octTree->range(Sphere<RankedValue>(sphere.center, sphere.radius)))
    {
        size_t numOwners = point.owners.size();
        for(size_t i = 0; i < numOwners; i++)
        {
            ranks.insert(point.owners[i]);
        }
    }
    return ranks;
}

template<typename T, int max_ranks_per_leaf>
boost::container::flat_set<int> DistributedOctTree<T, max_ranks_per_leaf>::getIntersectingRanksFlat(const Sphere<T> &sphere) const
{
    boost::container::flat_set<int> ranks;
    if(this->flatNodes_.empty() || this->flatMaskWords_ == 0)
    {
        return ranks;
    }

    const typename T::coord_type radiusThreshold = (1 + TOLERANCE) * (sphere.radius * sphere.radius);
    if(!flatSphereBoxIntersection(this->flatNodes_[0].ll, this->flatNodes_[0].ur, sphere.center, radiusThreshold))
    {
        return ranks;
    }

    const size_t maskWords = this->flatMaskWords_;
    constexpr size_t kInlineWords = 8; // up to 512 ranks on stack with zero heap allocations
    std::uint64_t inlineFound[kInlineWords] = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<std::uint64_t> heapFound;
    std::uint64_t *found = inlineFound;
    if(maskWords > kInlineWords)
    {
        heapFound.assign(maskWords, std::uint64_t(0));
        found = heapFound.data();
    }

    auto hasUnseenRank = [maskWords, found](const std::uint64_t *nodeMask) -> bool
    {
        if(maskWords == 1)
        {
            return (nodeMask[0] & ~found[0]) != 0;
        }
        if(maskWords <= 4)
        {
            std::uint64_t unseen = 0;
            for(size_t w = 0; w < maskWords; ++w)
            {
                unseen |= (nodeMask[w] & ~found[w]);
            }
            return unseen != 0;
        }
        for(size_t w = 0; w < maskWords; ++w)
        {
            if((nodeMask[w] & ~found[w]) != 0)
            {
                return true;
            }
        }
        return false;
    };

    const std::uint64_t *const masksBase = this->flatSubtreeMasks_.data();
    if(!hasUnseenRank(masksBase))
    {
        return ranks;
    }

    if(this->flatNodes_[0].isLeaf != 0)
    {
        for(size_t w = 0; w < maskWords; ++w)
        {
            found[w] |= masksBase[w];
        }
    }
    else
    {
        constexpr size_t kInlineStack = 512;
        std::int32_t inlineStack[kInlineStack];
        std::vector<std::int32_t> heapStack;
        size_t stackTop = 0;
        bool usingHeapStack = false;
        inlineStack[stackTop++] = 0;

        auto pushNode = [&](std::int32_t nodeIdx)
        {
            if(!usingHeapStack)
            {
                if(stackTop < kInlineStack)
                {
                    inlineStack[stackTop++] = nodeIdx;
                    return;
                }
                heapStack.assign(inlineStack, inlineStack + stackTop);
                usingHeapStack = true;
            }
            heapStack.push_back(nodeIdx);
        };

        while(usingHeapStack ? !heapStack.empty() : (stackTop > 0))
        {
            std::int32_t nodeIdx = 0;
            if(usingHeapStack)
            {
                nodeIdx = heapStack.back();
                heapStack.pop_back();
            }
            else
            {
                nodeIdx = inlineStack[--stackTop];
            }

            const std::uint64_t *const nodeMask = masksBase + static_cast<size_t>(nodeIdx) * maskWords;
            if(!hasUnseenRank(nodeMask))
            {
                continue;
            }

            const FlatNode &node = this->flatNodes_[static_cast<size_t>(nodeIdx)];
            if(node.childCount == 0)
            {
                continue;
            }
            const std::int32_t firstChild = node.firstChild;
            const std::int32_t endChild = firstChild + static_cast<std::int32_t>(node.childCount);
            for(std::int32_t c = firstChild; c < endChild; ++c)
            {
                const std::uint64_t *const childMask = masksBase + static_cast<size_t>(c) * maskWords;
                if(!hasUnseenRank(childMask))
                {
                    continue;
                }
                const FlatNode &child = this->flatNodes_[static_cast<size_t>(c)];
                if(!flatSphereBoxIntersection(child.ll, child.ur, sphere.center, radiusThreshold))
                {
                    continue;
                }
                if(child.isLeaf != 0)
                {
                    for(size_t w = 0; w < maskWords; ++w)
                    {
                        found[w] |= childMask[w];
                    }
                }
                else
                {
                    pushNode(c);
                }
            }
        }
    }

    size_t totalRanks = 0;
    for(size_t w = 0; w < maskWords; ++w)
    {
        totalRanks += static_cast<size_t>(__builtin_popcountll(found[w]));
    }
    ranks.reserve(totalRanks);
    for(size_t w = 0; w < maskWords; ++w)
    {
        std::uint64_t bits = found[w];
        const int baseRank = static_cast<int>(w * 64);
        while(bits != 0)
        {
            const int bit = __builtin_ctzll(bits);
            ranks.insert(ranks.end(), baseRank + bit);
            bits &= (bits - 1);
        }
    }
    return ranks;
}

template<typename T, int max_ranks_per_leaf>
boost::container::flat_set<int> DistributedOctTree<T, max_ranks_per_leaf>::getIntersectingRanks(const Sphere<T> &sphere) const
{
    if(this->flatRoutingMode_ == 0)
    {
        return this->getIntersectingRanksReference(sphere);
    }
    boost::container::flat_set<int> flatRanks = this->getIntersectingRanksFlat(sphere);
    if(this->flatRoutingMode_ == 2)
    {
        const boost::container::flat_set<int> refRanks = this->getIntersectingRanksReference(sphere);
        if(flatRanks.size() != refRanks.size() ||
           !std::equal(flatRanks.begin(), flatRanks.end(), refRanks.begin()))
        {
            throw std::runtime_error(
                "MADVORO_VERIFY_MISMATCH: DistributedOctTree::getIntersectingRanks flat mirror differs from reference");
        }
    }
    return flatRanks;
}

template<typename T, int max_ranks_per_leaf>
template<typename U>
std::vector<rank_t> DistributedOctTree<T, max_ranks_per_leaf>::GetRanksOfPoint(const U &point) const
{
    const RankedValue &value = this->octTree->GetContainingNodeValue(point);
    std::vector<rank_t> ranks;
    for(const rank_t &rank : value.owners)
    {
        ranks.push_back(rank);
    }
    return ranks;
}

template<typename T, int max_ranks_per_leaf>
template<typename U>
std::vector<std::pair<typename T::coord_type, typename T::coord_type>> DistributedOctTree<T, max_ranks_per_leaf>::getClosestFurthestPointsByRanksReference(const U &point) const
{
    const typename T::coord_type &maxVal = std::numeric_limits<typename T::coord_type>::max();
    const typename T::coord_type &minVal = std::numeric_limits<typename T::coord_type>::lowest();
    
    std::pair<T, T> initialPair = std::make_pair<T, T>(T(maxVal, maxVal, maxVal), T(minVal, minVal, minVal));
    std::vector<std::pair<typename T::coord_type, typename T::coord_type>> distances(this->size, {maxVal, minVal});

    std::vector<const DistributedOctTreeNode*> nodes;
    if(this->octTree != nullptr && this->octTree->getRoot() != nullptr)
    {
        nodes.reserve(this->getDepth() * CHILDREN);
        nodes.push_back(this->octTree->getRoot());
    }

    while(!nodes.empty())
    {
        const DistributedOctTreeNode *node = nodes.back();
        nodes.pop_back();

        if(!node->isLeaf)
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                if(node->children[i] != nullptr)
                {
                    nodes.push_back(node->children[i]);
                }
            }
            continue;
        }
        // node is a value node
        typename T::coord_type closestDist = 0, furthestDist = 0;
        DistributedOctTree<T, max_ranks_per_leaf>::leafDistances(node, point, closestDist, furthestDist);
        size_t numOwners = node->value.owners.size();

        for(size_t i = 0; i < numOwners; i++)
        {
            int owner = node->value.owners[i];
            if(distances[owner].first > closestDist)
            {
                distances[owner].first = closestDist;
            }
            if(distances[owner].second < furthestDist)
            {
                distances[owner].second = furthestDist;
            }
        }
    }
    return distances;
}

template<typename T, int max_ranks_per_leaf>
template<typename U>
std::vector<std::pair<typename T::coord_type, typename T::coord_type>> DistributedOctTree<T, max_ranks_per_leaf>::getClosestFurthestPointsByRanksFlat(const U &point) const
{
    const typename T::coord_type maxVal = std::numeric_limits<typename T::coord_type>::max();
    const typename T::coord_type minVal = std::numeric_limits<typename T::coord_type>::lowest();
    std::vector<std::pair<typename T::coord_type, typename T::coord_type>> distances(this->size, {maxVal, minVal});

    for(const FlatLeafEntry &leaf : this->flatLeaves_)
    {
        typename T::coord_type closestDist = 0, furthestDist = 0;
        DistributedOctTree<T, max_ranks_per_leaf>::flatLeafDistances(leaf.box, point, closestDist, furthestDist);
        const size_t end = static_cast<size_t>(leaf.ownerBegin) + static_cast<size_t>(leaf.ownerCount);
        for(size_t j = static_cast<size_t>(leaf.ownerBegin); j < end; ++j)
        {
            const int owner = this->flatLeafOwners_[j];
            if(distances[owner].first > closestDist)
            {
                distances[owner].first = closestDist;
            }
            if(distances[owner].second < furthestDist)
            {
                distances[owner].second = furthestDist;
            }
        }
    }
    return distances;
}

template<typename T, int max_ranks_per_leaf>
template<typename U>
std::vector<std::pair<typename T::coord_type, typename T::coord_type>> DistributedOctTree<T, max_ranks_per_leaf>::getClosestFurthestPointsByRanks(const U &point) const
{
    if(this->flatRoutingMode_ == 0)
    {
        return this->getClosestFurthestPointsByRanksReference(point);
    }
    std::vector<std::pair<typename T::coord_type, typename T::coord_type>> flatDistances =
        this->getClosestFurthestPointsByRanksFlat(point);
    if(this->flatRoutingMode_ == 2)
    {
        const std::vector<std::pair<typename T::coord_type, typename T::coord_type>> refDistances =
            this->getClosestFurthestPointsByRanksReference(point);
        if(flatDistances.size() != refDistances.size())
        {
            throw std::runtime_error(
                "MADVORO_VERIFY_MISMATCH: DistributedOctTree::getClosestFurthestPointsByRanks size mismatch");
        }
        using CoordT = typename T::coord_type;
        for(size_t i = 0; i < flatDistances.size(); ++i)
        {
            if(std::memcmp(&flatDistances[i].first, &refDistances[i].first, sizeof(CoordT)) != 0 ||
               std::memcmp(&flatDistances[i].second, &refDistances[i].second, sizeof(CoordT)) != 0)
            {
                throw std::runtime_error(
                    "MADVORO_VERIFY_MISMATCH: DistributedOctTree::getClosestFurthestPointsByRanks bit mismatch for owner " +
                    std::to_string(i));
            }
        }
    }
    return flatDistances;
}

template<typename T, int max_ranks_per_leaf>
template<typename U>
void DistributedOctTree<T, max_ranks_per_leaf>::leafDistances(const DistributedOctTreeNode *node, const U &point, typename T::coord_type &closestDist, typename T::coord_type &furthestDist)
{
    T closestPoint, furthestPoint;
    closestPoint = node->boundingBox.closestPoint(point);
    furthestPoint = node->boundingBox.furthestPoint(point);
    closestDist = 0;
    furthestDist = 0;
    #ifdef USE_VCL_VECTORIZATION
        Vec8d diff(closestPoint[0] - point[0], closestPoint[1] - point[1], closestPoint[2] - point[2],
                    furthestPoint[0] - point[0], furthestPoint[1] - point[1], furthestPoint[2] - point[2],
                    0, 0);
        Vec8d dist = diff * diff;
        closestDist = dist[0] + dist[1] + dist[2];
        furthestDist = dist[3] + dist[4] + dist[5];
    #else // USE_VCL_VECTORIZATION
        closestDist += (closestPoint[0] - point[0]) * (closestPoint[0] - point[0]);
        furthestDist += (furthestPoint[0] - point[0]) * (furthestPoint[0] - point[0]);
        closestDist += (closestPoint[1] - point[1]) * (closestPoint[1] - point[1]);
        furthestDist += (furthestPoint[1] - point[1]) * (furthestPoint[1] - point[1]);
        closestDist += (closestPoint[2] - point[2]) * (closestPoint[2] - point[2]);
        furthestDist += (furthestPoint[2] - point[2]) * (furthestPoint[2] - point[2]);
    #endif // USE_VCL_VECTORIZATION
}

template<typename T, int max_ranks_per_leaf>
template<typename U>
void DistributedOctTree<T, max_ranks_per_leaf>::flatLeafDistances(const FlatLeafBox &box, const U &point, typename T::coord_type &closestDist, typename T::coord_type &furthestDist)
{
    using CoordT = typename T::coord_type;
    CoordT closestPoint[3];
    CoordT furthestPoint[3];
    #ifdef USE_VCL_VECTORIZATION
        const Vec8d boundariesVec(box.ll[0], box.ll[1], box.ll[2], box.ur[0], box.ur[1], box.ur[2], 0, 0);
        const Vec8d closestQuery(point[0], point[1], point[2], point[0], point[1], point[2], 0, 0);
        const Vec8db closestCmp = closestQuery < boundariesVec;
        for(int i = 0; i < DIM; i++)
        {
            if(closestCmp[i])
            {
                closestPoint[i] = box.ll[i];
            }
            else if(closestCmp[i + DIM])
            {
                closestPoint[i] = point[i];
            }
            else
            {
                closestPoint[i] = box.ur[i];
            }
        }
        const Vec4d llVec(box.ll[0], box.ll[1], box.ll[2], 0);
        const Vec4d urVec(box.ur[0], box.ur[1], box.ur[2], 0);
        const Vec4d llPlusUrVec = llVec + urVec;
        const Vec4d furthestQuery(point[0], point[1], point[2], 0);
        const Vec4db furthestCmp = (2 * furthestQuery) > llPlusUrVec;
        for(int i = 0; i < DIM; i++)
        {
            if(furthestCmp[i])
            {
                furthestPoint[i] = box.ll[i];
            }
            else
            {
                furthestPoint[i] = box.ur[i];
            }
        }
        const Vec8d diff(closestPoint[0] - point[0], closestPoint[1] - point[1], closestPoint[2] - point[2],
                         furthestPoint[0] - point[0], furthestPoint[1] - point[1], furthestPoint[2] - point[2],
                         0, 0);
        const Vec8d dist = diff * diff;
        closestDist = dist[0] + dist[1] + dist[2];
        furthestDist = dist[3] + dist[4] + dist[5];
    #else // USE_VCL_VECTORIZATION
        for(int i = 0; i < DIM; i++)
        {
            if(point[i] < box.ll[i])
            {
                closestPoint[i] = box.ll[i];
            }
            else if(point[i] < box.ur[i])
            {
                closestPoint[i] = point[i];
            }
            else
            {
                closestPoint[i] = box.ur[i];
            }
        }
        for(int i = 0; i < DIM; i++)
        {
            if(point[i] < ((box.ll[i] + box.ur[i]) * 0.5))
            {
                furthestPoint[i] = box.ll[i];
            }
            else
            {
                furthestPoint[i] = box.ur[i];
            }
        }
        closestDist = 0;
        furthestDist = 0;
        closestDist += (closestPoint[0] - point[0]) * (closestPoint[0] - point[0]);
        furthestDist += (furthestPoint[0] - point[0]) * (furthestPoint[0] - point[0]);
        closestDist += (closestPoint[1] - point[1]) * (closestPoint[1] - point[1]);
        furthestDist += (furthestPoint[1] - point[1]) * (furthestPoint[1] - point[1]);
        closestDist += (closestPoint[2] - point[2]) * (closestPoint[2] - point[2]);
        furthestDist += (furthestPoint[2] - point[2]) * (furthestPoint[2] - point[2]);
    #endif // USE_VCL_VECTORIZATION
}

template<typename T, int max_ranks_per_leaf>
void DistributedOctTree<T, max_ranks_per_leaf>::buildOwnerLeafIndex() const
{
    if(this->ownerLeavesBuilt)
    {
        return;
    }
    if(this->flatRoutingMode_ != 0)
    {
        std::vector<size_t> counts(static_cast<size_t>(this->size), 0);
        for(const FlatLeafEntry &leaf : this->flatLeaves_)
        {
            const size_t end = static_cast<size_t>(leaf.ownerBegin) + static_cast<size_t>(leaf.ownerCount);
            for(size_t j = static_cast<size_t>(leaf.ownerBegin); j < end; ++j)
            {
                ++counts[static_cast<size_t>(this->flatLeafOwners_[j])];
            }
        }
        std::vector<size_t> offsets(static_cast<size_t>(this->size) + 1, 0);
        for(int r = 0; r < this->size; ++r)
        {
            offsets[static_cast<size_t>(r) + 1] = offsets[static_cast<size_t>(r)] + counts[static_cast<size_t>(r)];
        }
        std::vector<FlatLeafBox> data(offsets[static_cast<size_t>(this->size)]);
        std::vector<size_t> cursor = offsets;
        for(const FlatLeafEntry &leaf : this->flatLeaves_)
        {
            const size_t end = static_cast<size_t>(leaf.ownerBegin) + static_cast<size_t>(leaf.ownerCount);
            for(size_t j = static_cast<size_t>(leaf.ownerBegin); j < end; ++j)
            {
                const size_t ownerIdx = static_cast<size_t>(this->flatLeafOwners_[j]);
                data[cursor[ownerIdx]++] = leaf.box;
            }
        }
        this->ownerLeafBoxesData_ = std::move(data);
        this->ownerLeafBoxesOffsets_ = std::move(offsets);
        this->indexedLeafCount = this->flatLeaves_.size();
        if(this->flatRoutingMode_ == 1)
        {
            this->ownerLeavesBuilt = true;
            return;
        }
    }
    // The traversal of getClosestFurthestPointsByRanks, so each owner lists exactly the leaves the dense scan
    // charges to it.
    std::vector<std::vector<const DistributedOctTreeNode*>> index(this->size);
    size_t leafCount = 0;
    std::vector<const DistributedOctTreeNode*> nodes;
    if(this->octTree != nullptr && this->octTree->getRoot() != nullptr)
    {
        nodes.reserve(this->getDepth() * CHILDREN);
        nodes.push_back(this->octTree->getRoot());
    }
    while(!nodes.empty())
    {
        const DistributedOctTreeNode *node = nodes.back();
        nodes.pop_back();

        if(!node->isLeaf)
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                if(node->children[i] != nullptr)
                {
                    nodes.push_back(node->children[i]);
                }
            }
            continue;
        }
        ++leafCount;
        size_t numOwners = node->value.owners.size();
        for(size_t i = 0; i < numOwners; i++)
        {
            index[node->value.owners[i]].push_back(node);
        }
    }
    this->ownerLeaves = std::move(index);
    this->indexedLeafCount = leafCount;
    this->ownerLeavesBuilt = true;
}

template<typename T, int max_ranks_per_leaf>
template<typename U>
std::pair<typename T::coord_type, typename T::coord_type> DistributedOctTree<T, max_ranks_per_leaf>::getClosestFurthestPointOfRank(const U &point, int owner, size_t &leavesEvaluated) const
{
    const typename T::coord_type &maxVal = std::numeric_limits<typename T::coord_type>::max();
    const typename T::coord_type &minVal = std::numeric_limits<typename T::coord_type>::lowest();
    std::pair<typename T::coord_type, typename T::coord_type> result(maxVal, minVal);
    this->buildOwnerLeafIndex();
    if(owner < 0 || owner >= this->size)
    {
        throw std::out_of_range("DistributedOctTree::getClosestFurthestPointOfRank: owner outside the communicator");
    }
    if(this->flatRoutingMode_ != 0)
    {
        const size_t begin = this->ownerLeafBoxesOffsets_[static_cast<size_t>(owner)];
        const size_t end = this->ownerLeafBoxesOffsets_[static_cast<size_t>(owner) + 1];
        const size_t flatCount = end - begin;
        leavesEvaluated += flatCount;
        for(size_t idx = begin; idx < end; ++idx)
        {
            typename T::coord_type closestDist = 0, furthestDist = 0;
            DistributedOctTree<T, max_ranks_per_leaf>::flatLeafDistances(this->ownerLeafBoxesData_[idx], point, closestDist, furthestDist);
            if(result.first > closestDist)
            {
                result.first = closestDist;
            }
            if(result.second < furthestDist)
            {
                result.second = furthestDist;
            }
        }
        if(this->flatRoutingMode_ == 2)
        {
            const std::vector<const DistributedOctTreeNode*> &refLeaves = this->ownerLeaves[owner];
            std::pair<typename T::coord_type, typename T::coord_type> refResult(maxVal, minVal);
            for(const DistributedOctTreeNode *node : refLeaves)
            {
                typename T::coord_type closestDist = 0, furthestDist = 0;
                DistributedOctTree<T, max_ranks_per_leaf>::leafDistances(node, point, closestDist, furthestDist);
                if(refResult.first > closestDist)
                {
                    refResult.first = closestDist;
                }
                if(refResult.second < furthestDist)
                {
                    refResult.second = furthestDist;
                }
            }
            using CoordT = typename T::coord_type;
            if(flatCount != refLeaves.size() ||
               std::memcmp(&result.first, &refResult.first, sizeof(CoordT)) != 0 ||
               std::memcmp(&result.second, &refResult.second, sizeof(CoordT)) != 0)
            {
                throw std::runtime_error(
                    "MADVORO_VERIFY_MISMATCH: DistributedOctTree::getClosestFurthestPointOfRank flat leaf boxes differ from reference for owner " +
                    std::to_string(owner));
            }
        }
        return result;
    }
    const std::vector<const DistributedOctTreeNode*> &leaves = this->ownerLeaves[owner];
    leavesEvaluated += leaves.size();
    for(const DistributedOctTreeNode *node : leaves)
    {
        typename T::coord_type closestDist = 0, furthestDist = 0;
        DistributedOctTree<T, max_ranks_per_leaf>::leafDistances(node, point, closestDist, furthestDist);
        // The comparisons of getClosestFurthestPointsByRanks.
        if(result.first > closestDist)
        {
            result.first = closestDist;
        }
        if(result.second < furthestDist)
        {
            result.second = furthestDist;
        }
    }
    return result;
}


template<typename T, int max_ranks_per_leaf>
std::vector<T> DistributedOctTree<T, max_ranks_per_leaf>::getRankValues(int _rank) const
{
    std::vector<T> values;
    std::vector<const DistributedOctTreeNode*> nodes;
    nodes.reserve(this->getDepth() * CHILDREN);

    nodes.push_back(this->octTree->getRoot());

    while(!nodes.empty())
    {
        const DistributedOctTreeNode *node = nodes.back();
        nodes.pop_back();

        if(node == nullptr)
        {
            continue;
        }

        size_t numOwners = node->value.owners.size();

        if(numOwners == 0)
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                nodes.push_back(node->children[i]);
            }
        }
        else
        {
            if(std::find(node->value.owners.cbegin(), node->value.owners.cend(), _rank) != node->value.owners.cend())
            {
                // is an owner
                values.emplace_back(node->value.value);
            }
        }
    }
    return values;
}

template<typename T, int max_ranks_per_leaf>
std::vector<BoundingBox<T>> DistributedOctTree<T, max_ranks_per_leaf>::getRankBoundingBoxes(int _rank) const
{
    std::vector<BoundingBox<T>> boxes;
    std::vector<const DistributedOctTreeNode*> nodes;
    nodes.reserve(this->getDepth() * CHILDREN);

    nodes.push_back(this->octTree->getRoot());

    while(!nodes.empty())
    {
        const DistributedOctTreeNode *node = nodes.back();
        nodes.pop_back();

        if(node == nullptr)
        {
            continue;
        }

        size_t numOwners = node->value.owners.size();

        if(numOwners == 0)
        {
            // several owners
            for(int i = 0; i < CHILDREN; i++)
            {
                nodes.push_back(node->children[i]);
            }
        }
        else
        {
            if(std::find(node->value.owners.cbegin(), node->value.owners.cend(), _rank) != node->value.owners.cend())
            {
                // is an owner
                boxes.emplace_back(BoundingBox<T>(node->boundingBox.getLL(), node->boundingBox.getUR()));
            }
        }
    }
    return boxes;
}

template<typename T, int max_ranks_per_leaf>
std::vector<BoundingBox<T>> DistributedOctTree<T, max_ranks_per_leaf>::getRankBoundingBoxesUnique(int _rank) const
{
    std::vector<BoundingBox<T>> boxes;
    std::vector<const DistributedOctTreeNode*> nodes;
    nodes.reserve(this->getDepth() * CHILDREN);

    nodes.push_back(this->octTree->getRoot());

    while(!nodes.empty())
    {
        const DistributedOctTreeNode *node = nodes.back();
        nodes.pop_back();

        if(node == nullptr)
        {
            continue;
        }

        size_t numOwners = node->value.owners.size();

        if(numOwners == 0)
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                nodes.push_back(node->children[i]);
            }
        }
        else
        {
            if(*std::min_element(node->value.owners.cbegin(), node->value.owners.cend()) == _rank)
            {
                // is an owner
                boxes.emplace_back(BoundingBox<T>(node->boundingBox.getLL().value, node->boundingBox.getUR().value));
            }
        }
    }
    return boxes;
}

template<typename T, int max_ranks_per_leaf>
std::vector<std::vector<BoundingBox<T>>> DistributedOctTree<T, max_ranks_per_leaf>::getBoundingBoxesOfRanks(void) const
{
    std::vector<std::vector<BoundingBox<T>>> boxes(this->size);
    std::vector<const DistributedOctTreeNode*> nodes;
    nodes.reserve(this->getDepth() * CHILDREN);

    nodes.push_back(this->octTree->getRoot());

    while(!nodes.empty())
    {
        const DistributedOctTreeNode *node = nodes.back();
        nodes.pop_back();

        if(node == nullptr)
        {
            continue;
        }

        size_t numOwners = node->value.owners.size();

        if(numOwners == 0)
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                nodes.push_back(node->children[i]);
            }
        }
        else
        {
            for(int _rank : node->value.owners)
            {
                boxes[_rank].push_back(node->boundingBox);
            }
        }
    }
    return boxes;
}

template<typename T, int max_ranks_per_leaf>
std::vector<BoundingBox<T>> DistributedOctTree<T, max_ranks_per_leaf>::getBigBoundingBoxesOfRanks(void) const
{
    const BoundingBox<T> &rootBB = this->octTree->getRoot()->boundingBox;
    std::vector<std::pair<T, T>> boxes(this->size, {rootBB.getUR(), rootBB.getLL()});
    std::vector<const DistributedOctTreeNode*> nodes;
    nodes.reserve(this->getDepth() * CHILDREN);

    nodes.push_back(this->octTree->getRoot());

    while(!nodes.empty())
    {
        const DistributedOctTreeNode *node = nodes.back();
        nodes.pop_back();

        if(node == nullptr)
        {
            continue;
        }

        size_t numOwners = node->value.owners.size();

        if(numOwners == 0)
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                nodes.push_back(node->children[i]);
            }
        }
        else
        {
            const T &BB_ll = node->boundingBox.getLL();
            const T &BB_ur = node->boundingBox.getUR();
            for(int _rank : node->value.owners)
            {
                boxes[_rank].first[0] = std::min(boxes[_rank].first[0], BB_ll[0]);
                boxes[_rank].second[0] = std::max(boxes[_rank].second[0], BB_ur[0]);
                boxes[_rank].first[1] = std::min(boxes[_rank].first[1], BB_ll[1]);
                boxes[_rank].second[1] = std::max(boxes[_rank].second[1], BB_ur[1]);
                boxes[_rank].first[2] = std::min(boxes[_rank].first[2], BB_ll[2]);
                boxes[_rank].second[2] = std::max(boxes[_rank].second[2], BB_ur[2]);
            }
        }
    }
    std::vector<BoundingBox<T>> returnBoundingBoxes;
    for(int _rank = 0; _rank < this->size; _rank++)
    {
        returnBoundingBoxes.push_back(BoundingBox<T>(boxes[_rank].first, boxes[_rank].second));
    }
    return returnBoundingBoxes;
}


template<typename T, int max_ranks_per_leaf>
std::vector<std::vector<direction_t>> DistributedOctTree<T, max_ranks_per_leaf>::getRankDirections(int _rank) const
{
    std::vector<std::vector<direction_t>> directions;
    std::vector<const DistributedOctTreeNode*> nodes;
    nodes.reserve(this->getDepth() * CHILDREN);

    nodes.push_back(this->octTree->getRoot());

    while(!nodes.empty())
    {
        const DistributedOctTreeNode *node = nodes.back();
        nodes.pop_back();

        if(node == nullptr)
        {
            continue;
        }

        size_t numOwners = node->value.owners.size();

        if(numOwners == 0)
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                nodes.push_back(node->children[i]);
            }
        }
        else
        {
            if(std::find(node->value.owners.cbegin(), node->value.owners.cend(), _rank) != node->value.owners.cend())
            {
                // is an owner
                size_t directionsLength = std::distance(node->value.directions, std::find(node->value.directions, node->value.directions + MAX_DIRECTIONS_SIZE, PATH_END_DIRECTION)) + 1; // + 1 for the `PATH_END_DIRECTION`
                directions.push_back(std::vector(node->value.directions, node->value.directions + directionsLength));
            }
        }
    }
    return directions;
}

template<typename T, int max_ranks_per_leaf>
std::vector<const typename DistributedOctTree<T, max_ranks_per_leaf>::DistributedOctTreeNode*>
    DistributedOctTree<T, max_ranks_per_leaf>::getValuesIf(const std::function<bool(const DistributedOctTreeNode*)> &ifOpenFunction, const std::function<bool(const DistributedOctTreeNode*)> &ifAddValueFunction) const
{
    std::vector<const DistributedOctTreeNode*> nodes = {this->octTree->getRoot()};
    nodes.reserve(this->getDepth() * CHILDREN);

    std::vector<const DistributedOctTreeNode*> result;

    while(not nodes.empty())
    {
        const DistributedOctTreeNode *node = nodes.back();
        nodes.pop_back();
        if(node == nullptr)
        {
            continue;
        }
        if(node->isLeaf)
        {
            if(ifAddValueFunction(node))
            {
                result.push_back(node);
            }
            continue;
        }
        if(ifOpenFunction(node))
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                nodes.push_back(node->children[i]);
            }
        }
    }
    return result;
}


#endif // DISTRIBUTED_OCTTREE_HPP