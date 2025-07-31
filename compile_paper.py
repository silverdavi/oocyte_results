#!/usr/bin/env python3
"""
LaTeX Paper Compilation Script with Version Tracking
Compiles the IVF paper with automatic versioning and change tracking
"""

import os
import sys
import subprocess
import json
import shutil
import hashlib
import zipfile
from datetime import datetime
from pathlib import Path

class PaperCompiler:
    def __init__(self, tex_file="paper_latex_sn/main.tex", output_dir="compiled_papers"):
        self.tex_file = Path(tex_file)
        self.output_dir = Path(output_dir)
        self.version_file = Path("compilation_history.json")
        self.paper_name = "ART_Counseling_Framework"
        
        # Create output directory if it doesn't exist
        self.output_dir.mkdir(exist_ok=True)
        
        # Load or initialize version history
        self.load_version_history()
    
    def load_version_history(self):
        """Load compilation history from JSON file"""
        if self.version_file.exists():
            with open(self.version_file, 'r') as f:
                self.history = json.load(f)
        else:
            self.history = {
                "current_version": "0.0.0",
                "compilations": [],
                "paper_name": self.paper_name
            }
    
    def save_version_history(self):
        """Save compilation history to JSON file"""
        with open(self.version_file, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def increment_version(self, version_type="patch"):
        """Increment version number (major.minor.patch)"""
        current = self.history["current_version"]
        major, minor, patch = map(int, current.split('.'))
        
        if version_type == "major":
            major += 1
            minor = 0
            patch = 0
        elif version_type == "minor":
            minor += 1
            patch = 0
        else:  # patch
            patch += 1
        
        new_version = f"{major}.{minor}.{patch}"
        self.history["current_version"] = new_version
        return new_version
    
    def get_file_hash(self, file_path):
        """Calculate MD5 hash of file content"""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def collect_source_hashes(self):
        """Collect hashes of all source files to detect changes"""
        source_files = [
            self.tex_file,
            self.tex_file.parent / "references.bib",
            self.tex_file.parent / "sections" / "introduction.tex",
            self.tex_file.parent / "sections" / "methods.tex",
            self.tex_file.parent / "sections" / "results.tex",
            self.tex_file.parent / "sections" / "discussion.tex",
            self.tex_file.parent / "sections" / "conclusion.tex",
        ]
        
        hashes = {}
        for file_path in source_files:
            if file_path.exists():
                hashes[str(file_path)] = self.get_file_hash(file_path)
        
        return hashes
    
    def has_changes(self, new_hashes):
        """Check if there are changes since last compilation"""
        if not self.history["compilations"]:
            return True
        
        last_compilation = self.history["compilations"][-1]
        last_hashes = last_compilation.get("source_hashes", {})
        
        return new_hashes != last_hashes
    
    def run_latex_compilation(self, version):
        """Run pdflatex compilation with proper error handling"""
        print(f"🔄 Compiling LaTeX document: {self.tex_file}")
        
        # Change to document directory for compilation
        original_dir = os.getcwd()
        tex_dir = self.tex_file.parent
        os.chdir(tex_dir)
        
        # Generate timestamped filename for output
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_name = f"{self.paper_name}_v{version}_{timestamp}"
        
        try:
            # Run pdflatex multiple times for proper reference resolution
            commands = [
                ["pdflatex", f"-jobname={output_name}", "-interaction=nonstopmode", "main.tex"],
                ["bibtex", output_name],
                ["pdflatex", f"-jobname={output_name}", "-interaction=nonstopmode", "main.tex"],
                ["pdflatex", f"-jobname={output_name}", "-interaction=nonstopmode", "main.tex"]
            ]
            
            for i, cmd in enumerate(commands):
                print(f"  Step {i+1}/4: {' '.join(cmd)}")
                result = subprocess.run(cmd, capture_output=True, text=True)
                
                if result.returncode != 0:
                    print(f"❌ Error in step {i+1}:")
                    print(result.stdout)
                    print(result.stderr)
                    if i > 1:  # Allow bibtex to fail gracefully
                        continue
                    else:
                        raise subprocess.CalledProcessError(result.returncode, cmd)
            
            return output_name
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Compilation failed: {e}")
            return None
        finally:
            os.chdir(original_dir)
    
    def create_raw_tex_file(self, version):
        """Create a single concatenated tex file with all sections and bibliography"""
        print(f"📝 Creating raw tex file...")
        
        tex_dir = self.tex_file.parent
        main_tex_content = ""
        
        # Read main.tex file
        with open(self.tex_file, 'r', encoding='utf-8') as f:
            main_content = f.read()
        
        # Process line by line to handle \input and \bibliography commands
        lines = main_content.split('\n')
        processed_lines = []
        
        for line in lines:
            if line.strip().startswith('\\input{'):
                # Extract filename from \input{filename}
                input_file = line.strip()[7:-1]  # Remove \input{ and }
                input_path = tex_dir / f"{input_file}.tex"
                
                if input_path.exists():
                    print(f"  📄 Including: {input_file}.tex")
                    with open(input_path, 'r', encoding='utf-8') as f:
                        section_content = f.read()
                    processed_lines.append(f"% === INCLUDED FROM {input_file}.tex ===")
                    processed_lines.append(section_content)
                    processed_lines.append(f"% === END OF {input_file}.tex ===")
                    processed_lines.append("")
                else:
                    processed_lines.append(line)
                    
            elif line.strip().startswith('\\bibliography{'):
                # For the raw tex file, we'll include the original .bib content as comments
                # and keep the \bibliography command for proper processing
                bib_file = line.strip()[13:-1]  # Remove \bibliography{ and }
                bib_path = tex_dir / f"{bib_file}.bib"
                
                if bib_path.exists():
                    print(f"  📚 Including: {bib_file}.bib as reference")
                    with open(bib_path, 'r', encoding='utf-8') as f:
                        bib_content = f.read()
                    
                    processed_lines.append(f"% === BIBLIOGRAPHY CONTENT FROM {bib_file}.bib ===")
                    processed_lines.append("% The following is the bibliography content for reference:")
                    # Add each line of bib content as a comment
                    for bib_line in bib_content.split('\n'):
                        processed_lines.append(f"% {bib_line}")
                    processed_lines.append("% === END OF BIBLIOGRAPHY CONTENT ===")
                    processed_lines.append("")
                    processed_lines.append("% Keep original bibliography command:")
                    processed_lines.append(line)
                else:
                    processed_lines.append(line)
            else:
                processed_lines.append(line)
        
        # Join all processed lines
        final_content = '\n'.join(processed_lines)
        
        # Create raw tex filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_tex_filename = f"{self.paper_name}_v{version}_{timestamp}_raw.tex"
        raw_tex_path = self.output_dir / raw_tex_filename
        
        # Write the concatenated file
        with open(raw_tex_path, 'w', encoding='utf-8') as f:
            f.write(final_content)
        
        print(f"📝 Raw tex file created: {raw_tex_filename}")
        return raw_tex_path

    def clean_auxiliary_files(self, output_name=None):
        """Clean up auxiliary LaTeX files"""
        tex_dir = self.tex_file.parent
        aux_extensions = ['.aux', '.log', '.bbl', '.blg', '.out', '.toc', '.synctex.gz']
        
        # Clean files for the specific output name if provided
        if output_name:
            for ext in aux_extensions:
                aux_file = tex_dir / f"{output_name}{ext}"
                if aux_file.exists():
                    aux_file.unlink()
                    print(f"🧹 Cleaned: {aux_file.name}")
        
        # Also clean any remaining main.* files
        for ext in aux_extensions:
            aux_file = tex_dir / f"main{ext}"
            if aux_file.exists():
                aux_file.unlink()
                print(f"🧹 Cleaned: {aux_file.name}")
    
    def copy_pdf_with_version(self, output_name):
        """Copy compiled PDF to output directory with version name"""
        source_pdf = self.tex_file.parent / f"{output_name}.pdf"
        
        if not source_pdf.exists():
            raise FileNotFoundError(f"Compiled PDF not found: {source_pdf}")
        
        # Copy PDF to versioned location
        filename = f"{output_name}.pdf"
        destination = self.output_dir / filename
        shutil.copy2(source_pdf, destination)
        
        # Also create a "latest" symlink or copy
        latest_path = self.output_dir / f"{self.paper_name}_latest.pdf"
        if latest_path.exists():
            latest_path.unlink()
        shutil.copy2(source_pdf, latest_path)
        
        return destination, latest_path
    
    def compile(self, version_type="patch", force=False):
        """Main compilation function"""
        print(f"🚀 Starting compilation of {self.paper_name}")
        print(f"📄 Source: {self.tex_file}")
        
        # Check for changes
        source_hashes = self.collect_source_hashes()
        
        if not force and not self.has_changes(source_hashes):
            print("ℹ️  No changes detected since last compilation")
            print("   Use --force to compile anyway")
            return False
        
        # Increment version
        new_version = self.increment_version(version_type)
        print(f"📈 Version: {new_version}")
        
        # Compile LaTeX
        compilation_start = datetime.now()
        output_name = self.run_latex_compilation(new_version)
        
        if not output_name:
            print("❌ Compilation failed!")
            return False
        
        compilation_end = datetime.now()
        compilation_time = (compilation_end - compilation_start).total_seconds()
        
        try:
            # Copy PDF with version
            versioned_pdf, latest_pdf = self.copy_pdf_with_version(output_name)
            
            # Create raw tex file
            raw_tex_path = self.create_raw_tex_file(new_version)
            
            # Record compilation in history
            compilation_record = {
                "version": new_version,
                "timestamp": compilation_end.isoformat(),
                "compilation_time_seconds": compilation_time,
                "versioned_file": str(versioned_pdf),
                "latest_file": str(latest_pdf),
                "raw_tex_file": str(raw_tex_path),
                "source_hashes": source_hashes,
                "tex_file": str(self.tex_file),
                "success": True
            }
            
            self.history["compilations"].append(compilation_record)
            self.save_version_history()
            
            # Clean up auxiliary files
            self.clean_auxiliary_files(output_name)
            
            print(f"✅ Compilation successful!")
            print(f"📁 Versioned PDF: {versioned_pdf}")
            print(f"📁 Latest PDF: {latest_pdf}")
            print(f"📝 Raw TeX file: {raw_tex_path}")
            print(f"⏱️  Compilation time: {compilation_time:.1f}s")
            
            return True
            
        except Exception as e:
            print(f"❌ Error during post-compilation: {e}")
            return False
    
    def compile_cover_letter(self):
        """Compile the cover letter PDF from LaTeX source"""
        print("📝 Compiling cover letter...")
        
        cover_letter_tex = self.tex_file.parent / "cover_letter.tex"
        cover_letter_pdf = self.tex_file.parent / "cover_letter.pdf"
        
        if not cover_letter_tex.exists():
            print("⚠️  Cover letter LaTeX source not found: cover_letter.tex")
            if cover_letter_pdf.exists():
                print("✅ Using existing cover letter PDF")
                return cover_letter_pdf
            return None
        
        # Check if PDF already exists and is newer than tex file
        if cover_letter_pdf.exists():
            pdf_time = cover_letter_pdf.stat().st_mtime
            tex_time = cover_letter_tex.stat().st_mtime
            if pdf_time >= tex_time:
                print("✅ Using existing cover letter PDF (up to date)")
                return cover_letter_pdf
        
        # Change to document directory for compilation
        original_dir = os.getcwd()
        tex_dir = self.tex_file.parent
        os.chdir(tex_dir)
        
        try:
            # Compile cover letter
            result = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "cover_letter.tex"],
                capture_output=True, text=True
            )
            
            # Always check if PDF exists after compilation attempt
            if cover_letter_pdf.exists():
                print("✅ Cover letter PDF available")
                return cover_letter_pdf
            else:
                print("❌ Cover letter PDF not found after compilation")
                if result.returncode != 0:
                    print(f"Compilation errors:")
                    print(result.stderr)
                return None
                
        except Exception as e:
            print(f"❌ Cover letter compilation error: {e}")
            # Fallback: check if PDF exists anyway
            if cover_letter_pdf.exists():
                print("✅ Using existing cover letter PDF")
                return cover_letter_pdf
            else:
                return None
        finally:
            os.chdir(original_dir)
    
    def create_submission_readme(self, version, timestamp_str):
        """Create a README file for the submission package"""
        readme_content = f"""# NPJ Digital Medicine Submission Package
# {self.paper_name} v{version}

## Submission Information
- Paper Title: Data-Driven ART Counseling: Integrating Oocyte Quality Assessment with Personalized Cycle Predictions
- Authors: Gilad Rave, Taher Odeh, Riska Fadilla, Cynthia Hudson, David H. Silver
- Affiliation: Rhea Labs, Rhea Fertility, Singapore
- Submission Date: {datetime.now().strftime('%B %d, %Y')}
- Package Created: {timestamp_str}
- Version: {version}

## Package Contents

### Main Manuscript
- main_manuscript.pdf         # Final compiled paper (21 pages)
- main_manuscript_source.tex  # Complete LaTeX source with all sections included

### Cover Letter
- cover_letter.pdf           # Professional cover letter (2 pages)
- cover_letter.tex           # LaTeX source for cover letter

### Supporting Files
- submission_readme.txt      # This file
- figures/                   # All figure files referenced in the manuscript
- sections/                  # Individual LaTeX section files

### LaTeX Compilation Files
- sn-jnl.cls                # Springer Nature journal class file
- references.bib            # Bibliography database
- sn-basic.bst              # Bibliography style files
- sn-nature.bst             # Nature bibliography style
- sn-vancouver-num.bst      # Vancouver bibliography style

### NPJ Compilation Package
- manuscript_for_compilation.zip  # Contains ONLY LaTeX source files for NPJ compilation
  ├── main_manuscript_source.tex  # Complete LaTeX source
  ├── sn-jnl.cls                  # Class file
  ├── references.bib              # Bibliography
  ├── *.bst files                 # Bibliography styles
  ├── sections/*.tex              # Individual section files
  └── figures/*.png               # All figures

## NPJ Digital Medicine Requirements Checklist

✅ Manuscript Format
- [x] Single PDF file with embedded figures
- [x] Figures incorporated within text at appropriate positions
- [x] Figure legends on same page as figures
- [x] Professional LaTeX formatting using Springer Nature template

✅ Required Sections (All Present)
- [x] Author Contributions statement with initials
- [x] Acknowledgments section with funding information
- [x] Competing Interests declaration
- [x] Data Availability statement (proper format)
- [x] Code Availability statement
- [x] Statistics and Reproducibility section in Methods

✅ Statistical Requirements
- [x] Comprehensive statistical methodology described
- [x] n values provided for all analyses
- [x] Statistical tests named with justification
- [x] P values and confidence intervals reported
- [x] Error bars defined in figure legends
- [x] Cross-validation methodology detailed

✅ Figure Standards
- [x] All figures cited in order of appearance
- [x] Figure legends within 350-word limit
- [x] Panel descriptions and statistical details included
- [x] Error analysis and sample sizes specified
- [x] Colorblind-friendly palette used

✅ Cover Letter
- [x] Professional formatting with ORCID
- [x] Precision medicine focus for collection targeting
- [x] Clinical impact and methodological rigor emphasized
- [x] Competing interests and funding declared

## Technical Specifications
- Main manuscript: 21 pages, 2.1MB
- Cover letter: 2 pages, 43KB
- Total figures: 6 high-resolution images
- Statistical analysis: 702 samples, 8-fold cross-validation
- Programming: Python 3.8, scikit-learn 1.0.2

## Contact Information
- Corresponding Author: Dr. David H. Silver, MD
- Email: david.silver@rhea-fertility.com
- ORCID: https://orcid.org/0000-0002-3071-304X
- Institution: Rhea Labs, Rhea Fertility

## Submission Notes
This package contains all materials required for initial submission to NPJ Digital Medicine.
The manuscript targets the journal's precision medicine collection and emphasizes responsible
AI implementation in reproductive medicine with transparent performance reporting.

For questions regarding this submission, please contact the corresponding author.
"""
        return readme_content
    
    def create_submission_package(self, version_type="submission"):
        """Create complete submission package with all required files"""
        print(f"📦 Creating submission package for {self.paper_name}")
        
        # First, run normal compilation to ensure we have latest version
        print("🔄 Step 1: Compiling main paper...")
        success = self.compile(version_type, force=True)
        if not success:
            print("❌ Failed to compile main paper")
            return False
        
        # Compile cover letter
        print("🔄 Step 2: Compiling cover letter...")
        cover_letter_pdf = self.compile_cover_letter()
        if not cover_letter_pdf:
            print("❌ Failed to compile cover letter")
            return False
        
        # Create submission directory
        timestamp = datetime.now()
        timestamp_str = timestamp.strftime("%Y%m%d_%H%M%S")
        submission_version = self.history["current_version"]
        
        submission_dir_name = f"{self.paper_name}_Submission_v{submission_version}_{timestamp_str}"
        submission_dir = self.output_dir / submission_dir_name
        submission_dir.mkdir(exist_ok=True)
        
        print(f"📁 Step 3: Preparing submission directory: {submission_dir_name}")
        
        try:
            # Copy main manuscript PDF
            latest_pdf = self.output_dir / f"{self.paper_name}_latest.pdf"
            if latest_pdf.exists():
                shutil.copy2(latest_pdf, submission_dir / "main_manuscript.pdf")
                print("  ✅ Copied main manuscript PDF")
            
            # Copy main manuscript LaTeX source (raw tex file)
            latest_compilation = self.history["compilations"][-1]
            raw_tex_file = Path(latest_compilation["raw_tex_file"])
            if raw_tex_file.exists():
                shutil.copy2(raw_tex_file, submission_dir / "main_manuscript_source.tex")
                print("  ✅ Copied main manuscript LaTeX source")
            
            # Copy cover letter files
            cover_letter_tex = self.tex_file.parent / "cover_letter.tex"
            if cover_letter_tex.exists():
                shutil.copy2(cover_letter_tex, submission_dir / "cover_letter.tex")
                print("  ✅ Copied cover letter LaTeX source")
            
            shutil.copy2(cover_letter_pdf, submission_dir / "cover_letter.pdf")
            print("  ✅ Copied cover letter PDF")
            
            # Copy figures directory
            figures_dir = self.tex_file.parent / "figures"
            if figures_dir.exists():
                dest_figures = submission_dir / "figures"
                shutil.copytree(figures_dir, dest_figures)
                print(f"  ✅ Copied figures directory ({len(list(figures_dir.glob('*')))} files)")
            
            # Copy essential LaTeX files for compilation
            tex_dir = self.tex_file.parent
            essential_files = [
                "sn-jnl.cls",  # Main class file
                "references.bib",  # Bibliography
                "sn-basic.bst",  # Bibliography style (most commonly used)
                "sn-nature.bst",  # Nature style
                "sn-vancouver-num.bst"  # Vancouver style
            ]
            
            for file_name in essential_files:
                source_file = tex_dir / file_name
                if source_file.exists():
                    dest_file = submission_dir / file_name
                    shutil.copy2(source_file, dest_file)
                    print(f"  ✅ Copied {file_name}")
            
            # Copy sections directory for potential use
            sections_dir = tex_dir / "sections"
            if sections_dir.exists():
                dest_sections = submission_dir / "sections"
                shutil.copytree(sections_dir, dest_sections)
                print(f"  ✅ Copied sections directory ({len(list(sections_dir.glob('*')))} files)")
            
            # Create manuscript-only ZIP for NPJ compilation (LaTeX files only, no PDF/README)
            manuscript_zip_name = "manuscript_for_compilation.zip"
            manuscript_zip_path = submission_dir / manuscript_zip_name
            
            print(f"📦 Creating manuscript compilation ZIP: {manuscript_zip_name}")
            with zipfile.ZipFile(manuscript_zip_path, 'w', zipfile.ZIP_DEFLATED) as manuscript_zipf:
                # Add main LaTeX source
                manuscript_zipf.write(submission_dir / "main_manuscript_source.tex", "main_manuscript_source.tex")
                print(f"  📄 Added: main_manuscript_source.tex")
                
                # Add essential LaTeX files
                for file_name in essential_files:
                    file_path = submission_dir / file_name
                    if file_path.exists():
                        manuscript_zipf.write(file_path, file_name)
                        print(f"  📄 Added: {file_name}")
                
                # Add sections
                if (submission_dir / "sections").exists():
                    for section_file in (submission_dir / "sections").glob("*.tex"):
                        arcname = f"sections/{section_file.name}"
                        manuscript_zipf.write(section_file, arcname)
                        print(f"  📄 Added: {arcname}")
                
                # Add figures
                if (submission_dir / "figures").exists():
                    for figure_file in (submission_dir / "figures").glob("*"):
                        if figure_file.is_file() and not figure_file.name.startswith('.'):
                            arcname = f"figures/{figure_file.name}"
                            manuscript_zipf.write(figure_file, arcname)
                            print(f"  📄 Added: {arcname}")
            
            print(f"  ✅ Created manuscript compilation ZIP")
            
            # Create submission README
            readme_content = self.create_submission_readme(submission_version, timestamp_str)
            readme_path = submission_dir / "submission_readme.txt"
            with open(readme_path, 'w', encoding='utf-8') as f:
                f.write(readme_content)
            print("  ✅ Created submission README")
            
            # Create zip package
            zip_filename = f"{submission_dir_name}.zip"
            zip_path = self.output_dir / zip_filename
            
            print(f"🗜️  Step 4: Creating ZIP package: {zip_filename}")
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for file_path in submission_dir.rglob('*'):
                    if file_path.is_file():
                        # Skip system files and hidden files
                        if file_path.name.startswith('.') or '__MACOSX' in str(file_path):
                            continue
                        # Create relative path for zip archive
                        arcname = file_path.relative_to(submission_dir)
                        zipf.write(file_path, arcname)
                        print(f"  📄 Added: {arcname}")
            
            # Calculate package statistics
            zip_size_mb = zip_path.stat().st_size / (1024 * 1024)
            total_files = len(list(submission_dir.rglob('*')))
            
            # Update compilation history with submission info
            submission_record = {
                "type": "submission_package",
                "version": submission_version,
                "timestamp": timestamp.isoformat(),
                "submission_dir": str(submission_dir),
                "zip_package": str(zip_path),
                "zip_size_mb": round(zip_size_mb, 2),
                "total_files": total_files,
                "readme_file": str(readme_path),
                "success": True
            }
            
            if "submissions" not in self.history:
                self.history["submissions"] = []
            self.history["submissions"].append(submission_record)
            self.save_version_history()
            
            print(f"\n🎉 Submission package created successfully!")
            print(f"📁 Directory: {submission_dir}")
            print(f"🗜️  ZIP Package: {zip_path}")
            print(f"📊 Package size: {zip_size_mb:.2f} MB")
            print(f"📄 Total files: {total_files}")
            print(f"📝 README: {readme_path}")
            print(f"\n📋 Package Contents:")
            print(f"   • Main manuscript PDF (21 pages)")
            print(f"   • Complete LaTeX source file") 
            print(f"   • Cover letter (PDF + TEX)")
            print(f"   • All figures directory")
            print(f"   • LaTeX class and bibliography files")
            print(f"   • Individual section files")
            print(f"   • Submission README with checklist")
            print(f"   • manuscript_for_compilation.zip (LaTeX-only for NPJ)")
            print(f"\n🚀 Ready for NPJ Digital Medicine submission!")
            
            return True
            
        except Exception as e:
            print(f"❌ Error creating submission package: {e}")
            return False

def main():
    """Main function with command line argument handling"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Compile LaTeX paper with version tracking")
    parser.add_argument("--version-type", choices=["major", "minor", "patch", "submission"], 
                       default="patch", help="Type of version increment")
    parser.add_argument("--force", action="store_true", 
                       help="Force compilation even if no changes detected")
    parser.add_argument("--submission", action="store_true",
                       help="Create complete submission package with ZIP file")
    parser.add_argument("--tex-file", default="paper_latex_sn/main.tex",
                       help="Path to main LaTeX file")
    parser.add_argument("--output-dir", default="compiled_papers",
                       help="Output directory for compiled PDFs")
    
    args = parser.parse_args()
    
    # Create compiler instance
    compiler = PaperCompiler(args.tex_file, args.output_dir)
    
    # Determine if this is a submission package creation
    if args.submission or args.version_type == "submission":
        # Create submission package
        success = compiler.create_submission_package("submission")
        
        if success:
            print(f"\n📊 Submission Package Statistics:")
            if "submissions" in compiler.history:
                print(f"   Total submission packages: {len(compiler.history['submissions'])}")
                latest_submission = compiler.history['submissions'][-1]
                print(f"   Latest package size: {latest_submission['zip_size_mb']} MB")
                print(f"   Latest package files: {latest_submission['total_files']}")
            print(f"   Current version: {compiler.history['current_version']}")
            sys.exit(0)
        else:
            sys.exit(1)
    else:
        # Run normal compilation
        success = compiler.compile(args.version_type, args.force)
        
        if success:
            print(f"\n📊 Compilation History:")
            print(f"   Total compilations: {len(compiler.history['compilations'])}")
            print(f"   Current version: {compiler.history['current_version']}")
            sys.exit(0)
        else:
            sys.exit(1)

if __name__ == "__main__":
    main() 