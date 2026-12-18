import {
  Shield, Database, BrainCircuit, Network, Sparkles,
  Code2, Cpu, Layers, Activity, ArrowDown, FlaskConical
} from 'lucide-react'
import './About.css'

const technologies = [
  'React', 'Vite', 'Python', 'FastAPI',
  'PyTorch', 'NumPy', 'Scikit-learn', 'Railway', 'Vercel'
]

function Stat({ value, label, detail }) {
  return (
    <div className="about-stat">
      <strong>{value}</strong>
      <span>{label}</span>
      <small>{detail}</small>
    </div>
  )
}

function Architecture({ number, title, subtitle, steps, icon: Icon }) {
  return (
    <article className="about-architecture">
      <div className="about-arch-heading">
        <div className="about-icon"><Icon size={22}/></div>
        <span>MODEL {number}</span>
      </div>
      <h3>{title}</h3>
      <p>{subtitle}</p>
      <div className="about-flow">
        {steps.map((step, index) => (
          <div className="about-flow-step" key={step}>
            <span>{step}</span>
            {index !== steps.length - 1 && <ArrowDown size={15}/>}
          </div>
        ))}
      </div>
    </article>
  )
}

export default function About() {
  return (
    <main className="about-page">

      <section className="about-hero">
        <div className="about-grid-bg"/>
        <div className="about-orb about-orb-one"/>
        <div className="about-orb about-orb-two"/>

        <div className="about-hero-content">
          <div className="about-kicker">
            <span className="about-live-dot"/>
            AI SECURITY RESEARCH / PROJECT OVERVIEW
          </div>

          <div className="about-brand">
            MAL<span>CL</span><i>◈</i>
          </div>

          <h1 className="about-project-title">
            MalCL: Leveraging GAN-Based Generative Replay
            <span> to Combat Catastrophic Forgetting in Malware Classification.</span>
          </h1>

          <div className="about-why">
            <h2>WHY ARE WE DOING THIS PROJECT?</h2>
            <p>
              Malware is constantly evolving, with new malware families
              emerging over time. When machine-learning models are trained
              only on newly collected malware, they can lose knowledge of
              previously learned threats. This problem is known as
              <strong> Catastrophic Forgetting.</strong>
            </p>
            <p>
              As highlighted in the reference research paper, this can
              create an opportunity for attackers to reuse older malware
              and evade updated detection systems. Generative Replay offers
              a research approach to this challenge by generating synthetic
              samples that represent previously learned malware data.
            </p>
            <h3>OUR PROJECT OBJECTIVE</h3>
            <p>
              To explore deep-learning-based malware classification and
              GAN-based synthetic feature generation using the EMBER
              dataset, contributing to research into more adaptable
              malware intelligence systems.
            </p>
          </div>

          <div className="about-hero-tags">
            <span><Shield size={14}/> CYBERSECURITY</span>
            <span><BrainCircuit size={14}/> DEEP LEARNING</span>
            <span><Network size={14}/> MALWARE INTELLIGENCE</span>
          </div>
        </div>

        <div className="about-visual">
          <div className="about-ring ring-one"/>
          <div className="about-ring ring-two"/>
          <div className="about-ring ring-three"/>
          <div className="about-core">
            <Shield size={52}/>
            <span>MALCL</span>
          </div>
          <div className="about-orbit-label orbit-label-one">AI</div>
          <div className="about-orbit-label orbit-label-two">ML</div>
          <div className="about-orbit-label orbit-label-three">◈</div>
        </div>

        <div className="about-scroll">
          <span>EXPLORE THE PROJECT</span>
          <ArrowDown size={16}/>
        </div>
      </section>

      <section className="about-section">
        <div className="about-section-heading">
          <span>01 / THE PROJECT</span>
          <h2>Inside <em>MalCL</em></h2>
          <p>
            A research environment combining machine learning,
            malware analysis and generative modelling.
          </p>
        </div>

        <div className="about-overview">
          <div className="about-overview-main">
            <div className="about-icon"><Sparkles size={23}/></div>
            <h3>Understanding malware through intelligence.</h3>
            <p>
              MalCL is a machine-learning research project focused on
              binary malware classification, malware-family
              identification and conditional synthetic feature
              generation. It combines trained deep-learning models
              with an interactive web application.
            </p>
          </div>

          <div className="about-overview-side">
            <div><span>RESEARCH FOCUS</span><strong>Malware Intelligence</strong></div>
            <div><span>LEARNING APPROACH</span><strong>Deep Learning</strong></div>
            <div><span>APPLICATION</span><strong>AI Security Research</strong></div>
          </div>
        </div>
      </section>

      <section className="about-dataset-section">
        <div className="about-section-heading">
          <span>02 / DATA FOUNDATION</span>
          <h2>One dataset. <em>One foundation.</em></h2>
          <p>Our complete project data workflow uses the EMBER dataset only.</p>
        </div>

        <div className="about-dataset-banner">
          <div className="about-dataset-glow"/>
          <div className="about-dataset-title">
            <div className="about-icon"><Database size={24}/></div>
            <div>
              <span>DATA SOURCE / 001</span>
              <h3>EMBER Dataset</h3>
              <p>THE ONLY DATASET USED IN THIS PROJECT</p>
            </div>
          </div>

          <div className="about-stats">
            <Stat value="2,381" label="FEATURES" detail="Input dimensions"/>
            <Stat value="57" label="FAMILIES" detail="Family output classes"/>
            <Stat value="02" label="CNN MODELS" detail="Binary + family"/>
          </div>
        </div>
      </section>

      <section className="about-section">
        <div className="about-section-heading">
          <span>03 / MODEL INTELLIGENCE</span>
          <h2>Two approaches. <em>One platform.</em></h2>
          <p>Classification and synthetic feature generation.</p>
        </div>

        <div className="about-architecture-grid">
          <Architecture
            number="01"
            title="CNN Classification"
            subtitle="Deep-learning models for binary and malware-family classification."
            icon={BrainCircuit}
            steps={['EMBER FEATURES', 'CONVOLUTION', 'FEATURE LEARNING', 'CLASSIFICATION']}
          />
          <Architecture
            number="02"
            title="Conditional GAN"
            subtitle="Family-conditioned synthetic feature generation and evaluation."
            icon={FlaskConical}
            steps={['FAMILY LABEL', 'GENERATOR', 'SYNTHETIC FEATURES', 'VALIDATION']}
          />
        </div>

        <div className="about-model-note">
          <Cpu size={19}/>
          <p>
            The CNN architecture uses convolutional layers, batch
            normalisation, ReLU activation, pooling, dropout and
            fully connected layers. The GAN training pipeline includes
            gradient penalty, class-wise feature matching and
            feature-presence loss.
          </p>
        </div>
      </section>

      <section className="about-timeline-section">
        <div className="about-section-heading">
          <span>04 / OUR IMPLEMENTATION</span>
          <h2>From data to <em>intelligence.</em></h2>
          <p>The main implementation components of the MalCL platform.</p>
        </div>

        <div className="about-timeline">
          {[
            ['01', 'EMBER data workflow', 'Prepare the 2,381-feature input representation.'],
            ['02', 'CNN classification', 'Build separate binary and family classification pipelines.'],
            ['03', 'Conditional generation', 'Train a GAN using malware-family conditioning.'],
            ['04', 'GAN evaluation', 'Evaluate feature presence and feature distributions.'],
            ['05', 'Web application', 'Connect the research workflow to a React frontend and backend API.']
          ].map(([number, title, description]) => (
            <div className="about-timeline-item" key={number}>
              <div className="about-timeline-number">{number}</div>
              <div>
                <h3>{title}</h3>
                <p>{description}</p>
              </div>
            </div>
          ))}
        </div>

        <div className="about-research-note">
          These describe our implemented project components. A definitive
          comparison of what differs from the reference research paper
          requires checking its full methodology.
        </div>
      </section>

      <section className="about-comparison-section">
        <div className="about-section-heading">
          <span>05 / RESEARCH COMPARISON</span>
          <h2>Reference paper. <em>Our implementation.</em></h2>
          <p>What we adopted, adapted and extended in our MalCL project.</p>
        </div>

        <div className="about-comparison-grid">
          <article className="about-comparison-card">
            <div className="about-comparison-label">REFERENCE PAPER</div>
            <h3>Foundational research</h3>
            <ul>
              <li>Generative replay for continual malware-family learning.</li>
              <li>GAN-based synthetic malware generation.</li>
              <li>Feature Matching Loss using discriminator representations.</li>
              <li>Replay sample selection using classifier representations and logit-based strategies.</li>
              <li>Experiments using EMBER and AZ-Class datasets.</li>
            </ul>
          </article>

          <article className="about-comparison-card about-comparison-ours">
            <div className="about-comparison-label">OUR MALCL IMPLEMENTATION</div>
            <h3>Extensions and adaptation</h3>
            <ul>
              <li>Conditional WGAN-GP with family-label embeddings and gradient penalty.</li>
              <li>Class-wise feature matching of real and generated feature means.</li>
              <li>Separate binary malware and 57-family CNN classification pipelines.</li>
              <li>EMBER-only workflow using 2,381 input features and 57 family classes.</li>
              <li>Integrated React, FastAPI and PyTorch web application for scanning, generation and model insights.</li>
            </ul>
          </article>
        </div>

        <div className="about-research-note">
          The reference paper already proposes generative replay, feature matching and classifier-based replay selection. We distinguish these reproduced concepts from our implementation extensions. The integrated web application demonstrates model functionality but does not by itself establish a paper-equivalent continual-learning evaluation.
        </div>
      </section>

      <section className="about-section">
        <div className="about-section-heading">
          <span>06 / TECHNOLOGY</span>
          <h2>Built with <em>modern tools.</em></h2>
          <p>The technologies used to develop and deploy the platform.</p>
        </div>

        <div className="about-tech-grid">
          {technologies.map((tech, index) => (
            <div className="about-tech" key={tech} style={{ '--delay': `${index * 70}ms` }}>
              <Code2 size={17}/>
              <span>{tech}</span>
            </div>
          ))}
        </div>
      </section>

      <section className="about-footer">
        <div className="about-footer-symbol"><Shield size={30}/></div>
        <span>THE MALCL RESEARCH PROJECT</span>
        <h2>Building a smarter approach to <em>malware intelligence.</em></h2>
        <p>AI SECURITY LAB · RESEARCH PROTOTYPE</p>
      </section>

    </main>
  )
}
