#ifndef DISTRIBUTED_OCTTREE_HPP
#define DISTRIBUTED_OCTTREE_HPP

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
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
    DistributedOctTree(const OctTree<T> *tree, bool detailedNodeInfo = false, const MPI_Comm &comm = MPI_COMM_WORLD);

    // Direct-partition constructor: builds the exact same DistributedOctTree directly from local points without
    // allocating a full local OctTree<T> when detailedNodeInfo is false.
    DistributedOctTree(const T &ll, const T &ur, const std::vector<T> &points, bool detailedNodeInfo = false, const MPI_Comm &comm = MPI_COMM_WORLD);

    ~DistributedOctTree(){delete this->octTree;};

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
    // both functions evaluate a leaf with flatLeafDistances. The per-owner leaf index is built lazily at the first call
    // (or by buildOwnerLeafIndex) and invalidated by patchLeafOwners; no MPI.
    template<typename U>
    std::pair<typename T::coord_type, typename T::coord_type> getClosestFurthestPointOfRank(const U &point, int owner, size_t &leavesEvaluated) const;

    // Per-leaf lower and upper squared-distance bounds to the CLOSEST point owned by `owner`:
    //   first  = min_{L in leaves(owner)} closestDist(point, L)
    //   second = min_{L in leaves(owner)} furthestDist(point, L)
    // On a freshly built tree (where every leaf carrying `owner` holds >= 1 point of `owner`), `second` is a strict
    // local upper bound even when `owner` holds spatially disjoint multi-segment Hilbert domains (whereas
    // getClosestFurthestPointOfRank takes max_L furthestDist across the rank's entire domain).
    // NOTE: After lazy tree reuse with point motion, point removal, or monotonic `patchLeafOwners`, a leaf carrying
    // `owner` may no longer hold a current point of `owner`; in that state `first` remains a valid lower bound (as
    // long as every current point's leaf carries `owner`), whereas `second` is not a strict upper bound and callers
    // using it for pruning must retry unpruned on 0 hits (as BigRangeAgent does).
    // Evaluates only `owner`'s leaves via the lazy per-owner leaf index; returns {max, max} if `owner` has 0 leaves. No MPI.
    template<typename U>
    std::pair<typename T::coord_type, typename T::coord_type> getClosestLeafBoundsOfRank(const U &point, int owner, size_t &leavesEvaluated) const;

    inline bool hasOwnerLeafIndex() const{return this->ownerLeavesBuilt.load(std::memory_order_acquire);};

    void buildOwnerLeafIndex() const;

    // Leaves visited by getClosestFurthestPointsByRanks (valid after buildOwnerLeafIndex).
    inline size_t getIndexedLeafCount() const{return this->indexedLeafCount;};

    // Walks flatNodes_ to find the existing leaf node index containing `point` using the exact OctTree split rule.
    // Because buildFlatMirror materializes all 8 child octants of every internal node (empty octants as isLeaf==2),
    // any finite point inside the root box lands in a valid leaf in O(depth) direct-indexed hops without null octants.
    // Returns -1 if `point` is NaN, lies outside the root box, or the global tree is completely empty.
    std::int32_t findContainingLeafNode(const T &point) const;

    // O(1) fast-path test: returns true iff `nodeIdx` is an occupied leaf whose closed AABB contains `point` and
    // whose owner bitmask includes `owner`.
    inline bool leafContainsAndOwnedBy(std::int32_t nodeIdx, const T &point, int owner) const
    {
        if(nodeIdx < 0 || static_cast<size_t>(nodeIdx) >= this->flatNodes_.size() ||
           owner < 0 || owner >= this->size || this->flatMaskWords_ == 0)
        {
            return false;
        }
        const FlatNode &node = this->flatNodes_[static_cast<size_t>(nodeIdx)];
        if(node.isLeaf != 1)
        {
            return false;
        }
        if(!(point[0] >= node.ll[0] && point[0] <= node.ur[0] &&
             point[1] >= node.ll[1] && point[1] <= node.ur[1] &&
             point[2] >= node.ll[2] && point[2] <= node.ur[2]))
        {
            return false;
        }
        const std::uint64_t *const mask =
            this->flatSubtreeMasks_.data() + static_cast<size_t>(nodeIdx) * this->flatMaskWords_;
        return (mask[static_cast<size_t>(owner) >> 6] &
                (std::uint64_t(1) << (static_cast<unsigned>(owner) & 63u))) != 0;
    }

    // O(1) test: returns true iff `nodeIdx` is an occupied leaf whose owner bitmask includes `owner`.
    inline bool leafOwnedBy(std::int32_t nodeIdx, int owner) const
    {
        if(nodeIdx < 0 || static_cast<size_t>(nodeIdx) >= this->flatNodes_.size() ||
           owner < 0 || owner >= this->size || this->flatMaskWords_ == 0)
        {
            return false;
        }
        if(this->flatNodes_[static_cast<size_t>(nodeIdx)].isLeaf != 1)
        {
            return false;
        }
        const std::uint64_t *const mask =
            this->flatSubtreeMasks_.data() + static_cast<size_t>(nodeIdx) * this->flatMaskWords_;
        return (mask[static_cast<size_t>(owner) >> 6] &
                (std::uint64_t(1) << (static_cast<unsigned>(owner) & 63u))) != 0;
    }

    // Returns the bounding box of an existing leaf node (nodeIdx from findContainingLeafNode).
    BoundingBox<T> getNodeBoundingBox(std::int32_t nodeIdx) const;

    // Collective: gathers newly touched (rank, leafNodeIdx) pairs across `comm`, appends each new owner to
    // flatLeaves_/flatLeafOwners_ and the matching octTree leaf, ORs its bit up flatSubtreeMasks_ to root, and
    // invalidates the lazy per-owner leaf index. Handles empty localLeafNodeIds cleanly.
    void patchLeafOwners(const std::vector<std::int32_t> &localLeafNodeIds);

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

    // Flat L2-resident mirror for getIntersectingRanks and getClosestFurthestPointsByRanks.
    // Built once at construction in BFS order so each node's non-null children are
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
    std::vector<std::int32_t> flatNodeParents_;
    std::vector<std::int32_t> flatNodeToLeaf_;
    std::vector<DistributedOctTreeNode*> flatLeafOctNodes_;

    // Per-owner leaf index of getClosestFurthestPointOfRank: contiguous flat leaf AABBs per rank. Built lazily and
    // invalidated by patchLeafOwners.
    mutable std::vector<FlatLeafBox> ownerLeafBoxesData_;
    mutable std::vector<size_t> ownerLeafBoxesOffsets_;
    mutable std::mutex ownerLeavesMutex_;
    mutable std::atomic<bool> ownerLeavesBuilt{false};
    mutable size_t indexedLeafCount = 0;

    // Squared distances from `point` to the closest and furthest points of a leaf's box. Never inlined, so the dense
    // and restricted lookups run the same machine code for a leaf and cannot round differently.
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

    void buildTreeHelper(DistributedOctTreeNode *newNode, const typename OctTree<T>::OctTreeNode *node, std::vector<direction_t> &directionsInMyTree);

    // Level-synchronous build without detailed node info: the same tree as buildTreeHelper, with one MPI_Allgather
    // per tree level instead of one per internal node.
    void buildTreeBatched(const OctTree<T> *tree);

    // Level-synchronous direct-partition build from local points without materializing a local OctTree<T>.
    void buildTreeBatchedDirect(const T &ll, const T &ur, const std::vector<T> &points);

    void buildTreeDirect(const T &ll, const T &ur, const std::vector<T> &points);

    void buildFlatMirror();

    void buildTree(const OctTree<T> *tree);

    #ifdef DEBUG_MODE
    bool validateHelper(const DistributedOctTreeNode *node) const;
    #endif // DEBUG_MODE
};

template<typename T, int max_ranks_per_leaf>
DistributedOctTree<T, max_ranks_per_leaf>::DistributedOctTree(const OctTree<T> *tree, bool detailedNodeInfo, const MPI_Comm &comm)
    : comm(comm), detailedNodeInfo(detailedNodeInfo)
{
    MPI_Comm_rank(this->comm, &this->rank);
    MPI_Comm_size(this->comm, &this->size);
    this->buildTree(tree);
    if(this->octTree != nullptr)
    {
        this->buildFlatMirror();
    }
}

template<typename T, int max_ranks_per_leaf>
DistributedOctTree<T, max_ranks_per_leaf>::DistributedOctTree(const T &ll, const T &ur, const std::vector<T> &points, bool detailedNodeInfo, const MPI_Comm &comm)
    : comm(comm), detailedNodeInfo(detailedNodeInfo)
{
    MPI_Comm_rank(this->comm, &this->rank);
    MPI_Comm_size(this->comm, &this->size);
    this->buildTreeDirect(ll, ur, points);
    if(this->octTree != nullptr)
    {
        this->buildFlatMirror();
    }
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

    this->octTree = new OctTree<RankedValue>(tree->getLL(), tree->getUR());
    this->treeSize = 0;
    if(this->detailedNodeInfo)
    {
        std::vector<direction_t> directions;
        directions.reserve(MAX_DIRECTIONS_SIZE);
        this->buildTreeHelper(this->octTree->getRoot(), tree->getRoot(), directions);
        return;
    }
    this->buildTreeBatched(tree);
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
    if(this->detailedNodeInfo)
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
    this->flatNodeParents_.clear();
    this->flatNodeToLeaf_.clear();
    this->flatLeafOctNodes_.clear();
    this->flatMaskWords_ = 0;

    if(this->octTree == nullptr || this->octTree->getRoot() == nullptr || this->size <= 0)
    {
        return;
    }

    const size_t maskWords = (static_cast<size_t>(this->size) + 63u) / 64u;
    this->flatMaskWords_ = maskWords;

    // BFS layout so all 8 child octants of every non-empty internal node are stored contiguously in octant order
    // 0..7 at [firstChild, firstChild + 8). Empty child octants are materialized in the flat mirror as empty leaves
    // (isLeaf == 2, owners == {}, subtree mask == 0) with zero OctTreeNode heap allocations, so findContainingLeafNode
    // never hits a null octant and getIntersectingRanks skips empty leaves in 1 branch without reading subtree masks.
    std::vector<DistributedOctTreeNode*> bfsNodes;
    bfsNodes.push_back(this->octTree->getRoot());
    this->flatNodes_.emplace_back();
    this->flatNodeParents_.push_back(-1);

    for(size_t idx = 0; idx < bfsNodes.size(); ++idx)
    {
        const DistributedOctTreeNode *const octNode = bfsNodes[idx];
        if(octNode == nullptr)
        {
            // Materialized empty leaf: flatNodes_[idx] was already populated when its parent expanded.
            continue;
        }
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
            bool hasAnyChild = false;
            for(int i = 0; i < CHILDREN; ++i)
            {
                if(octNode->children[i] != nullptr)
                {
                    hasAnyChild = true;
                    break;
                }
            }
            if(hasAnyChild)
            {
                const std::int32_t firstChildIdx = static_cast<std::int32_t>(bfsNodes.size());
                const typename T::coord_type midX = (boxLL[0] + boxUR[0]) / 2;
                const typename T::coord_type midY = (boxLL[1] + boxUR[1]) / 2;
                const typename T::coord_type midZ = (boxLL[2] + boxUR[2]) / 2;
                for(int i = 0; i < CHILDREN; ++i)
                {
                    if(octNode->children[i] != nullptr)
                    {
                        bfsNodes.push_back(octNode->children[i]);
                        this->flatNodes_.emplace_back();
                    }
                    else
                    {
                        bfsNodes.push_back(nullptr);
                        FlatNode emptyLeaf{};
                        emptyLeaf.ll[0] = ((i >> 2) & 1) ? midX : boxLL[0];
                        emptyLeaf.ur[0] = ((i >> 2) & 1) ? boxUR[0] : midX;
                        emptyLeaf.ll[1] = ((i >> 1) & 1) ? midY : boxLL[1];
                        emptyLeaf.ur[1] = ((i >> 1) & 1) ? boxUR[1] : midY;
                        emptyLeaf.ll[2] = (i & 1) ? midZ : boxLL[2];
                        emptyLeaf.ur[2] = (i & 1) ? boxUR[2] : midZ;
                        emptyLeaf.firstChild = -1;
                        emptyLeaf.childCount = 0;
                        emptyLeaf.isLeaf = static_cast<std::uint8_t>(2);
                        this->flatNodes_.push_back(emptyLeaf);
                    }
                    this->flatNodeParents_.push_back(static_cast<std::int32_t>(idx));
                }
                flat.firstChild = firstChildIdx;
                flat.childCount = static_cast<std::uint8_t>(CHILDREN);
            }
        }
        this->flatNodes_[idx] = flat;
    }

    const size_t totalNodes = this->flatNodes_.size();
    this->flatSubtreeMasks_.assign(totalNodes * maskWords, std::uint64_t(0));
    this->flatNodeToLeaf_.assign(totalNodes, -1);

    // Bottom-up mask aggregation (reverse BFS guarantees every child is processed before its parent).
    for(size_t idx = totalNodes; idx-- > 0;)
    {
        std::uint64_t *const nodeMask = this->flatSubtreeMasks_.data() + idx * maskWords;
        const FlatNode &flat = this->flatNodes_[idx];
        if(flat.isLeaf == 1)
        {
            DistributedOctTreeNode *const octNode = bfsNodes[idx];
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
            this->flatNodeToLeaf_[idx] = static_cast<std::int32_t>(this->flatLeaves_.size());
            this->flatLeaves_.push_back(leafEntry);
            this->flatLeafOctNodes_.push_back(octNode);
        }
        else if(flat.isLeaf == 2)
        {
            FlatLeafEntry leafEntry{};
            leafEntry.box.ll[0] = flat.ll[0];
            leafEntry.box.ll[1] = flat.ll[1];
            leafEntry.box.ll[2] = flat.ll[2];
            leafEntry.box.ur[0] = flat.ur[0];
            leafEntry.box.ur[1] = flat.ur[1];
            leafEntry.box.ur[2] = flat.ur[2];
            leafEntry.ownerBegin = static_cast<std::uint32_t>(this->flatLeafOwners_.size());
            leafEntry.ownerCount = 0;
            this->flatNodeToLeaf_[idx] = static_cast<std::int32_t>(this->flatLeaves_.size());
            this->flatLeaves_.push_back(leafEntry);
            this->flatLeafOctNodes_.push_back(nullptr);
        }
        else if(flat.childCount > 0)
        {
            const size_t firstChild = static_cast<size_t>(flat.firstChild);
            const size_t endChild = firstChild + static_cast<size_t>(flat.childCount);
            for(size_t c = firstChild; c < endChild; ++c)
            {
                if(this->flatNodes_[c].isLeaf == 2)
                {
                    continue;
                }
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
boost::container::flat_set<int> DistributedOctTree<T, max_ranks_per_leaf>::getIntersectingRanks(const Sphere<T> &sphere) const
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
    constexpr size_t kInlineWords = 32; // up to 2048 ranks on stack with zero heap allocations
    std::uint64_t inlineFound[kInlineWords] = {};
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
                const FlatNode &child = this->flatNodes_[static_cast<size_t>(c)];
                if(child.isLeaf == 2)
                {
                    continue;
                }
                const std::uint64_t *const childMask = masksBase + static_cast<size_t>(c) * maskWords;
                if(!hasUnseenRank(childMask))
                {
                    continue;
                }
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
std::vector<std::pair<typename T::coord_type, typename T::coord_type>> DistributedOctTree<T, max_ranks_per_leaf>::getClosestFurthestPointsByRanks(const U &point) const
{
    const typename T::coord_type maxVal = std::numeric_limits<typename T::coord_type>::max();
    const typename T::coord_type minVal = std::numeric_limits<typename T::coord_type>::lowest();
    std::vector<std::pair<typename T::coord_type, typename T::coord_type>> distances(this->size, {maxVal, minVal});

    for(const FlatLeafEntry &leaf : this->flatLeaves_)
    {
        if(leaf.ownerCount == 0)
        {
            continue;
        }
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
            if(point[i] > ((box.ll[i] + box.ur[i]) * 0.5))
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
std::int32_t DistributedOctTree<T, max_ranks_per_leaf>::findContainingLeafNode(const T &point) const
{
    if(this->flatNodes_.empty())
    {
        return -1;
    }
    const FlatNode &root = this->flatNodes_[0];
    if(!(point[0] >= root.ll[0] && point[0] <= root.ur[0] &&
         point[1] >= root.ll[1] && point[1] <= root.ur[1] &&
         point[2] >= root.ll[2] && point[2] <= root.ur[2]))
    {
        return -1;
    }

    std::int32_t cur = 0;
    while(true)
    {
        const FlatNode &node = this->flatNodes_[static_cast<size_t>(cur)];
        if(node.isLeaf != 0)
        {
            return (static_cast<size_t>(cur) < this->flatNodeToLeaf_.size() &&
                    this->flatNodeToLeaf_[static_cast<size_t>(cur)] >= 0)
                ? cur
                : -1;
        }
        if(node.childCount != CHILDREN || node.firstChild < 0)
        {
            return -1;
        }
        const typename T::coord_type midX = (node.ll[0] + node.ur[0]) / 2;
        const typename T::coord_type midY = (node.ll[1] + node.ur[1]) / 2;
        const typename T::coord_type midZ = (node.ll[2] + node.ur[2]) / 2;
        const int oct = ((midX < point[0]) ? 4 : 0) | ((midY < point[1]) ? 2 : 0) | ((midZ < point[2]) ? 1 : 0);
        cur = node.firstChild + oct;
    }
}

template<typename T, int max_ranks_per_leaf>
BoundingBox<T> DistributedOctTree<T, max_ranks_per_leaf>::getNodeBoundingBox(std::int32_t nodeIdx) const
{
    assert(nodeIdx >= 0 && static_cast<size_t>(nodeIdx) < this->flatNodes_.size());
    const std::int32_t leafIdx = this->flatNodeToLeaf_[static_cast<size_t>(nodeIdx)];
    if(leafIdx >= 0 && static_cast<size_t>(leafIdx) < this->flatLeafOctNodes_.size() &&
       this->flatLeafOctNodes_[static_cast<size_t>(leafIdx)] != nullptr)
    {
        const DistributedOctTreeNode *const octNode = this->flatLeafOctNodes_[static_cast<size_t>(leafIdx)];
        return BoundingBox<T>(octNode->boundingBox.getLL(), octNode->boundingBox.getUR());
    }
    const FlatNode &node = this->flatNodes_[static_cast<size_t>(nodeIdx)];
    T boxLL;
    T boxUR;
    boxLL[0] = node.ll[0];
    boxLL[1] = node.ll[1];
    boxLL[2] = node.ll[2];
    boxUR[0] = node.ur[0];
    boxUR[1] = node.ur[1];
    boxUR[2] = node.ur[2];
    return BoundingBox<T>(boxLL, boxUR);
}

template<typename T, int max_ranks_per_leaf>
void DistributedOctTree<T, max_ranks_per_leaf>::patchLeafOwners(const std::vector<std::int32_t> &localLeafNodeIds)
{
    if(this->size <= 0 || this->flatNodes_.empty() || this->flatMaskWords_ == 0)
    {
        return;
    }
    if(localLeafNodeIds.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
    {
        throw std::overflow_error("DistributedOctTree::patchLeafOwners: local patch count exceeds MPI int");
    }

    const int localCount = static_cast<int>(localLeafNodeIds.size());
    std::vector<int> recvCounts(static_cast<size_t>(this->size), 0);
    MPI_Allgather(&localCount, 1, MPI_INT, recvCounts.data(), 1, MPI_INT, this->comm);

    std::vector<int> displs(static_cast<size_t>(this->size), 0);
    size_t totalCount = 0;
    for(int r = 0; r < this->size; ++r)
    {
        if(totalCount > static_cast<size_t>(std::numeric_limits<int>::max()) - static_cast<size_t>(recvCounts[static_cast<size_t>(r)]))
        {
            throw std::overflow_error("DistributedOctTree::patchLeafOwners: global patch count exceeds MPI int");
        }
        displs[static_cast<size_t>(r)] = static_cast<int>(totalCount);
        totalCount += static_cast<size_t>(recvCounts[static_cast<size_t>(r)]);
    }
    if(totalCount == 0)
    {
        return;
    }

    std::vector<std::int32_t> gatheredNodes(totalCount);
    std::int32_t emptySendDummy = 0;
    const std::int32_t *const sendPtr = localLeafNodeIds.empty() ? &emptySendDummy : localLeafNodeIds.data();
    MPI_Allgatherv(sendPtr, localCount, MPI_INT32_T,
                   gatheredNodes.data(), recvCounts.data(), displs.data(), MPI_INT32_T,
                   this->comm);

    const size_t maskWords = this->flatMaskWords_;
    std::vector<std::pair<std::int32_t, int>> updates;
    updates.reserve(totalCount);
    for(int r = 0; r < this->size; ++r)
    {
        const int begin = displs[static_cast<size_t>(r)];
        const int end = begin + recvCounts[static_cast<size_t>(r)];
        const size_t wordIdx = static_cast<size_t>(r) >> 6;
        const std::uint64_t bitMask = std::uint64_t(1) << (static_cast<unsigned>(r) & 63u);
        for(int i = begin; i < end; ++i)
        {
            const std::int32_t nodeIdx = gatheredNodes[static_cast<size_t>(i)];
            if(nodeIdx < 0 || static_cast<size_t>(nodeIdx) >= this->flatNodes_.size())
            {
                continue;
            }
            if(this->flatNodes_[static_cast<size_t>(nodeIdx)].isLeaf == 0)
            {
                continue;
            }
            const std::int32_t leafIdx = this->flatNodeToLeaf_[static_cast<size_t>(nodeIdx)];
            if(leafIdx < 0 || static_cast<size_t>(leafIdx) >= this->flatLeaves_.size())
            {
                continue;
            }
            const std::uint64_t *const leafMask = this->flatSubtreeMasks_.data() + static_cast<size_t>(nodeIdx) * maskWords;
            if((leafMask[wordIdx] & bitMask) != 0)
            {
                continue;
            }
            updates.emplace_back(nodeIdx, r);
        }
    }
    if(updates.empty())
    {
        return;
    }

    std::sort(updates.begin(), updates.end());
    updates.erase(std::unique(updates.begin(), updates.end()), updates.end());

    // Pre-compute total owner entries appended across all groups in `updates` and reserve ONCE
    // with 2x geometric growth (calling exact-size reserve() inside the per-group loop disables
    // geometric growth in libstdc++ and triggers O(U^2) reallocations across segmented builds).
    size_t totalExtraOwners = 0;
    for(size_t scan = 0; scan < updates.size(); )
    {
        const std::int32_t nodeIdx = updates[scan].first;
        size_t scanEnd = scan + 1;
        while(scanEnd < updates.size() && updates[scanEnd].first == nodeIdx)
        {
            ++scanEnd;
        }
        const std::int32_t leafIdx = this->flatNodeToLeaf_[static_cast<size_t>(nodeIdx)];
        const size_t groupExtra = static_cast<size_t>(this->flatLeaves_[static_cast<size_t>(leafIdx)].ownerCount) + (scanEnd - scan);
        if(groupExtra > static_cast<size_t>(std::numeric_limits<std::uint32_t>::max()) ||
           totalExtraOwners > static_cast<size_t>(std::numeric_limits<std::uint32_t>::max()) - groupExtra)
        {
            throw std::overflow_error("DistributedOctTree::patchLeafOwners: flatLeafOwners_ overflow");
        }
        totalExtraOwners += groupExtra;
        scan = scanEnd;
    }
    if(this->flatLeafOwners_.size() > static_cast<size_t>(std::numeric_limits<std::uint32_t>::max()) - totalExtraOwners)
    {
        throw std::overflow_error("DistributedOctTree::patchLeafOwners: flatLeafOwners_ overflow");
    }
    const size_t neededOwners = this->flatLeafOwners_.size() + totalExtraOwners;
    if(this->flatLeafOwners_.capacity() < neededOwners)
    {
        const size_t cap = this->flatLeafOwners_.capacity();
        const size_t grown = (cap <= static_cast<size_t>(std::numeric_limits<std::uint32_t>::max()) / 2)
            ? (cap * 2)
            : static_cast<size_t>(std::numeric_limits<std::uint32_t>::max());
        this->flatLeafOwners_.reserve(std::max(neededOwners, grown));
    }

    std::vector<int> path;
    size_t gBegin = 0;
    while(gBegin < updates.size())
    {
        const std::int32_t nodeIdx = updates[gBegin].first;
        size_t gEnd = gBegin + 1;
        while(gEnd < updates.size() && updates[gEnd].first == nodeIdx)
        {
            ++gEnd;
        }
        const std::int32_t leafIdx = this->flatNodeToLeaf_[static_cast<size_t>(nodeIdx)];
        this->flatNodes_[static_cast<size_t>(nodeIdx)].isLeaf = static_cast<std::uint8_t>(1);
        FlatLeafEntry &leaf = this->flatLeaves_[static_cast<size_t>(leafIdx)];
        const size_t oldBegin = static_cast<size_t>(leaf.ownerBegin);
        const size_t oldCount = static_cast<size_t>(leaf.ownerCount);
        const size_t addCount = gEnd - gBegin;
        const size_t newBegin = this->flatLeafOwners_.size();
        for(size_t j = 0; j < oldCount; ++j)
        {
            const int prevOwner = this->flatLeafOwners_[oldBegin + j];
            this->flatLeafOwners_.push_back(prevOwner);
        }
        for(size_t u = gBegin; u < gEnd; ++u)
        {
            this->flatLeafOwners_.push_back(updates[u].second);
        }
        std::sort(this->flatLeafOwners_.begin() + static_cast<std::ptrdiff_t>(newBegin),
                  this->flatLeafOwners_.end());
        leaf.ownerBegin = static_cast<std::uint32_t>(newBegin);
        leaf.ownerCount = static_cast<std::uint32_t>(oldCount + addCount);

        // Lazily materialize matching octTree leaf if this was previously a flat-only empty octant.
        if(static_cast<size_t>(leafIdx) < this->flatLeafOctNodes_.size() &&
           this->flatLeafOctNodes_[static_cast<size_t>(leafIdx)] == nullptr &&
           this->octTree != nullptr && this->octTree->getRoot() != nullptr)
        {
            path.clear();
            bool validPath = true;
            std::int32_t cur = nodeIdx;
            const size_t maxSteps = this->flatNodes_.size();
            while(cur > 0 && path.size() < maxSteps)
            {
                const std::int32_t parentIdx = this->flatNodeParents_[static_cast<size_t>(cur)];
                if(parentIdx < 0 || static_cast<size_t>(parentIdx) >= maxSteps)
                {
                    validPath = false;
                    break;
                }
                path.push_back(static_cast<int>(cur - this->flatNodes_[static_cast<size_t>(parentIdx)].firstChild));
                cur = parentIdx;
            }
            if(validPath && cur == 0 && !path.empty())
            {
                DistributedOctTreeNode *octCur = this->octTree->getRoot();
                for(size_t p = path.size() - 1; p > 0 && octCur != nullptr; --p)
                {
                    const int oct = path[p];
                    octCur = (oct >= 0 && oct < CHILDREN) ? octCur->children[oct] : nullptr;
                }
                const int leafOct = path[0];
                if(octCur != nullptr && leafOct >= 0 && leafOct < CHILDREN)
                {
                    if(octCur->children[leafOct] == nullptr)
                    {
                        octCur->createChild(leafOct);
                        octCur->children[leafOct]->isLeaf = true;
                        octCur->children[leafOct]->depth = octCur->depth + 1;
                        ++this->treeSize;
                    }
                    this->flatLeafOctNodes_[static_cast<size_t>(leafIdx)] = octCur->children[leafOct];
                }
            }
        }

        if(static_cast<size_t>(leafIdx) < this->flatLeafOctNodes_.size() &&
           this->flatLeafOctNodes_[static_cast<size_t>(leafIdx)] != nullptr)
        {
            auto &owners = this->flatLeafOctNodes_[static_cast<size_t>(leafIdx)]->value.owners;
            for(size_t u = gBegin; u < gEnd; ++u)
            {
                owners.push_back(updates[u].second);
            }
            std::sort(owners.begin(), owners.end());
        }

        for(size_t u = gBegin; u < gEnd; ++u)
        {
            const int owner = updates[u].second;
            const size_t wordIdx = static_cast<size_t>(owner) >> 6;
            const std::uint64_t bitMask = std::uint64_t(1) << (static_cast<unsigned>(owner) & 63u);
            std::int32_t cur = nodeIdx;
            while(cur >= 0)
            {
                std::uint64_t &word = this->flatSubtreeMasks_[static_cast<size_t>(cur) * maskWords + wordIdx];
                if((word & bitMask) != 0)
                {
                    break;
                }
                word |= bitMask;
                cur = this->flatNodeParents_[static_cast<size_t>(cur)];
            }
        }
        gBegin = gEnd;
    }

    {
        std::lock_guard<std::mutex> lock(this->ownerLeavesMutex_);
        this->ownerLeavesBuilt.store(false, std::memory_order_release);
        this->ownerLeafBoxesData_.clear();
        this->ownerLeafBoxesOffsets_.clear();
        this->indexedLeafCount = 0;
    }
}

template<typename T, int max_ranks_per_leaf>
void DistributedOctTree<T, max_ranks_per_leaf>::buildOwnerLeafIndex() const
{
    if(this->ownerLeavesBuilt.load(std::memory_order_acquire))
    {
        return;
    }
    std::lock_guard<std::mutex> lock(this->ownerLeavesMutex_);
    if(this->ownerLeavesBuilt.load(std::memory_order_relaxed))
    {
        return;
    }
    std::vector<size_t> counts(static_cast<size_t>(this->size), 0);
    size_t nonEmptyLeaves = 0;
    for(const FlatLeafEntry &leaf : this->flatLeaves_)
    {
        if(leaf.ownerCount == 0)
        {
            continue;
        }
        ++nonEmptyLeaves;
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
        if(leaf.ownerCount == 0)
        {
            continue;
        }
        const size_t end = static_cast<size_t>(leaf.ownerBegin) + static_cast<size_t>(leaf.ownerCount);
        for(size_t j = static_cast<size_t>(leaf.ownerBegin); j < end; ++j)
        {
            const size_t ownerIdx = static_cast<size_t>(this->flatLeafOwners_[j]);
            data[cursor[ownerIdx]++] = leaf.box;
        }
    }
    this->ownerLeafBoxesData_ = std::move(data);
    this->ownerLeafBoxesOffsets_ = std::move(offsets);
    this->indexedLeafCount = nonEmptyLeaves;
    this->ownerLeavesBuilt.store(true, std::memory_order_release);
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
    const size_t begin = this->ownerLeafBoxesOffsets_[static_cast<size_t>(owner)];
    const size_t end = this->ownerLeafBoxesOffsets_[static_cast<size_t>(owner) + 1];
    leavesEvaluated += (end - begin);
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
    return result;
}

template<typename T, int max_ranks_per_leaf>
template<typename U>
std::pair<typename T::coord_type, typename T::coord_type> DistributedOctTree<T, max_ranks_per_leaf>::getClosestLeafBoundsOfRank(const U &point, int owner, size_t &leavesEvaluated) const
{
    const typename T::coord_type maxVal = std::numeric_limits<typename T::coord_type>::max();
    std::pair<typename T::coord_type, typename T::coord_type> result(maxVal, maxVal);
    this->buildOwnerLeafIndex();
    if(owner < 0 || owner >= this->size)
    {
        throw std::out_of_range("DistributedOctTree::getClosestLeafBoundsOfRank: owner outside the communicator");
    }
    const size_t begin = this->ownerLeafBoxesOffsets_[static_cast<size_t>(owner)];
    const size_t end = this->ownerLeafBoxesOffsets_[static_cast<size_t>(owner) + 1];
    leavesEvaluated += (end - begin);
    for(size_t idx = begin; idx < end; ++idx)
    {
        typename T::coord_type closestDist = 0, furthestDist = 0;
        DistributedOctTree<T, max_ranks_per_leaf>::flatLeafDistances(this->ownerLeafBoxesData_[idx], point, closestDist, furthestDist);
        if(closestDist < result.first)
        {
            result.first = closestDist;
        }
        if(furthestDist < result.second)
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