import json

def extract_and_print_filename_score(json_file):
    """
    Extract and print filename and score mappings from JSON file
    """
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Handle both single object and array of objects
        if isinstance(data, list):
            records = data
        else:
            records = [data]
        
        print("=" * 80)
        print("FILENAME AND SCORE MAPPINGS")
        print("=" * 80)
        
        total_mappings = 0
        all_scores = []
        
        for record_idx, record in enumerate(records):
            try:
                # Get query info if available
                query_info = record.get("query", {})
                query_id = query_info.get("id", f"Record {record_idx + 1}")
                query_text = query_info.get("query", "")
                
                if query_text:
                    print(f"\nQuery ID: {query_id}")
                    print(f"Query: {query_text[:100]}{'...' if len(query_text) > 100 else ''}")
                    print("-" * 80)
                
                # Navigate to documents
                documents = record.get("documents", [])
                
                if not documents:
                    print(f"No documents found in record {record_idx + 1}")
                    continue
                
                # Collect all documents with scores for sorting
                doc_scores = []
                for doc in documents:
                    # Get filename from metadata
                    metadata = doc.get("metadata", {})
                    filename = metadata.get("filename")
                    
                    # Get score from document level
                    score = doc.get("score")
                    
                    if filename is not None and score is not None:
                        doc_scores.append((filename, score))
                        all_scores.append(score)
                
                # Sort by score in descending order (highest first)
                doc_scores.sort(key=lambda x: x[1], reverse=True)
                
                # Print sorted documents
                for doc_idx, (filename, score) in enumerate(doc_scores, 1):
                    print(f"  Document {doc_idx:2d}: {filename:<40} | Score: {score:.8f}")
                    total_mappings += 1
                
                # Print any documents with missing data
                missing_count = len(documents) - len(doc_scores)
                if missing_count > 0:
                    print(f"  {missing_count} document(s) with missing filename or score")
                        
            except Exception as e:
                print(f"Warning: Error processing record {record_idx + 1}: {e}")
                continue
        
        # Print summary
        print("=" * 80)
        print(f"SUMMARY: {total_mappings} filename-score mappings found")
        
        if all_scores:
            print(f"Score Range: {min(all_scores):.8f} to {max(all_scores):.8f}")
            print(f"Average Score: {sum(all_scores)/len(all_scores):.8f}")
        print("=" * 80)
        
        return total_mappings
        
    except FileNotFoundError:
        print(f"❌ Error: File '{json_file}' not found.")
        return 0
    except json.JSONDecodeError as e:
        print(f"❌ Error: Invalid JSON format - {e}")
        return 0
    except Exception as e:
        print(f"❌ Error: {e}")
        return 0

# Example usage
if __name__ == "__main__":
    json_file = "annotated_resumes_array.json"  # or your actual JSON file name
    
    # Extract and print the mappings
    extract_and_print_filename_score(json_file)